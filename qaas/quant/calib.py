from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image


def load_calib_batches(
    calib_dir: str | Path,
    input_name: str,
    shape: tuple[int, ...],
    max_samples: int = 64,
) -> list[dict[str, np.ndarray]]:
    """Loads images from calib_dir into NCHW float32 batches; falls back to synthetic frames if empty."""
    root = Path(calib_dir)
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    files = sorted(
        [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    )[:max_samples]

    _, channels, height, width = (
        shape[0] if len(shape) == 4 else 1,
        shape[1] if len(shape) == 4 else 3,
        shape[2] if len(shape) == 4 and shape[2] > 0 else 640,
        shape[3] if len(shape) == 4 and shape[3] > 0 else 640,
    )

    batches: list[dict[str, np.ndarray]] = []
    rng = np.random.default_rng(42)

    if files:
        for file_path in files:
            with Image.open(file_path) as img:
                rgb = img.convert("RGB").resize((width, height))
                arr = np.asarray(rgb, dtype=np.float32) / 255.0
                if channels == 1:
                    arr = arr.mean(axis=2, keepdims=True)
                chw = np.transpose(arr, (2, 0, 1))[None, ...]
                batches.append({input_name: np.ascontiguousarray(chw, dtype=np.float32)})
    else:
        for _ in range(min(max_samples, 16)):
            arr = rng.random((1, channels, height, width), dtype=np.float32)
            batches.append({input_name: arr})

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

