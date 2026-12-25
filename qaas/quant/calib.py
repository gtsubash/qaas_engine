from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)


def load_calib_batches_with_meta(
    calib_dir: str | Path,
    input_name: str,
    shape: tuple[int, ...],
    max_samples: int = 64,
) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    """Loads images from calib_dir into NCHW float32 batches and returns calibration metadata.

    Falls back to synthetic random uniform [0, 1) frames with an explicit WARNING when
    `calib_dir` does not exist or contains no readable images.
    """
    if len(shape) != 4:
        raise ValueError(f"Expected 4D NCHW input shape for calibration, got {shape}")
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1, got {max_samples}")

    _, channels, height, width = (
        shape[0] if shape[0] > 0 else 1,
        shape[1] if shape[1] > 0 else 3,
        shape[2] if shape[2] > 0 else 640,
        shape[3] if shape[3] > 0 else 640,
    )
    if channels not in (1, 3):
        raise ValueError(f"Unsupported channel count {channels} for image calibration; expected 1 or 3.")

    root = Path(calib_dir)
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    files = (
        sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)[:max_samples]
        if root.exists()
        else []
    )

    batches: list[dict[str, np.ndarray]] = []
    skipped_files: list[str] = []

    for file_path in files:
        try:
            with Image.open(file_path) as img:
                rgb = img.convert("RGB").resize((width, height))
                arr = np.asarray(rgb, dtype=np.float32) / 255.0
                if channels == 1:
                    arr = arr.mean(axis=2, keepdims=True)
                chw = np.transpose(arr, (2, 0, 1))[None, ...]
                batches.append({input_name: np.ascontiguousarray(chw, dtype=np.float32)})
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            logger.warning("Skipping unreadable calibration image %s: %s", file_path, exc)
            skipped_files.append(str(file_path))

    if batches:
        source = "real"
    else:
        source = "synthetic"
        rng = np.random.default_rng(42)
        logger.warning(
            "No readable calibration images found in %s; falling back to %d synthetic random frames.",
            root,
            max_samples,
        )
        for _ in range(max_samples):
            arr = rng.random((1, channels, height, width), dtype=np.float32)
            batches.append({input_name: arr})

    metadata: dict[str, Any] = {
        "calibration_source": source,
        "sample_count": len(batches),
        "calib_dir": str(root),
        "skipped_files": skipped_files,
        "preprocessing": "stretch_rgb_0_1" if source == "real" else "uniform_random_0_1",
        "shape": [1, channels, height, width],
    }
    return batches, metadata


def load_calib_batches(
    calib_dir: str | Path,
    input_name: str,
    shape: tuple[int, ...],
    max_samples: int = 64,
) -> list[dict[str, np.ndarray]]:
    """Loads images from calib_dir into NCHW float32 batches; falls back to synthetic frames if empty."""
    batches, _ = load_calib_batches_with_meta(calib_dir, input_name, shape, max_samples=max_samples)
    return batches


class DictCalibrationDataReader(CalibrationDataReader):
    def __init__(self, batches: list[dict[str, np.ndarray]]) -> None:
        self._batches = batches
        self._iter: Iterator[dict[str, np.ndarray]] | None = None

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._iter is None:
            self._iter = iter(self._batches)
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._batches)

