#!/usr/bin/env python3
"""Isolated Hailo DFC compilation worker implementing docs/contracts/hailo_worker_contract.md (v1.0).

Intended to run inside `hailo_venv` where `hailo_sdk_client` is installed. Imports
`hailo_sdk_client` lazily so IPC round-trip tests can verify contract behavior without the SDK.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "1.0"


def _emit_result(result: dict[str, Any], json_out: Path | None) -> None:
    payload = json.dumps(result)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(payload, flush=True)


def _load_calib_array(calib_dir: Path | None, input_shape: tuple[int, ...] | None) -> Any:
    import numpy as np
    from PIL import Image

    if calib_dir is None or not calib_dir.exists():
        return None
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    files = sorted(p for p in calib_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not files:
        return None
    h = int(input_shape[1]) if input_shape and len(input_shape) >= 3 and input_shape[1] > 0 else 640
    w = int(input_shape[2]) if input_shape and len(input_shape) >= 4 and input_shape[2] > 0 else 640
    imgs = []
    for p in files[:64]:
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB").resize((w, h)), dtype=np.float32) / 255.0
            imgs.append(arr)
    return np.stack(imgs, axis=0) if imgs else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Hailo DFC compile worker (contract v1.0).")
    parser.add_argument("--onnx", type=Path, required=True, help="Input ONNX model path")
    parser.add_argument("--out", type=Path, required=True, help="Target .hef output path")
    parser.add_argument("--calib-dir", type=Path, default=None, help="Optional calibration image dir")
    parser.add_argument("--policy", type=Path, default=None, help="Optional policy.json path")
    parser.add_argument("--hw-arch", type=str, default="hailo8l", help="Target Hailo architecture")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON status output path")
    args = parser.parse_args()

    t0 = time.perf_counter()
    base: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "status": "error",
        "returncode": 1,
        "elapsed_s": 0.0,
        "hef_path": str(args.out),
        "hef_size_mb": None,
        "compiler_version": None,
        "error_stage": None,
        "error_message": None,
        "stdout_tail": "",
        "stderr_tail": "",
    }

    if not args.onnx.exists():
        base["error_stage"] = "io"
        base["error_message"] = f"Input ONNX file not found: {args.onnx}"
        base["elapsed_s"] = round(time.perf_counter() - t0, 3)
        _emit_result(base, args.json_out)
        return 1

    stage = "parse"
    try:
        import hailo_sdk_client  # type: ignore[import-not-found]
        from hailo_sdk_client import ClientRunner  # type: ignore[import-not-found]

        base["compiler_version"] = getattr(hailo_sdk_client, "__version__", "unknown")
        runner = ClientRunner(hw_arch=args.hw_arch)
        runner.translate_onnx_model(str(args.onnx), args.onnx.stem)

        stage = "optimize"
        calib_data = _load_calib_array(args.calib_dir, None)
        if args.policy and args.policy.exists():
            # Policy metadata is read cleanly without imposing Hailo-specific assumptions on qaas core.
            json.loads(args.policy.read_text(encoding="utf-8"))
        if calib_data is not None:
            runner.optimize(calib_data)
        else:
            runner.optimize_full_precision()

        stage = "compile"
        hef_bytes = runner.compile()

        stage = "io"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(hef_bytes)

        base["status"] = "ok"
        base["returncode"] = 0
        base["hef_size_mb"] = round(args.out.stat().st_size / (1024 * 1024), 3)
        base["elapsed_s"] = round(time.perf_counter() - t0, 3)
        _emit_result(base, args.json_out)
        return 0
    except Exception as exc:
        base["error_stage"] = stage
        base["error_message"] = f"{type(exc).__name__}: {exc}"
        base["elapsed_s"] = round(time.perf_counter() - t0, 3)
        _emit_result(base, args.json_out)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
