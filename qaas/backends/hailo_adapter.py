from __future__ import annotations

import subprocess
from pathlib import Path


def compile_hef_via_hailo_venv(
    onnx_path: str | Path,
    out_hef_path: str | Path,
    hailo_python: str = "/home/user/hailo_ws/hailo_venv/bin/python",
    worker_script: str = "/home/user/qaas_engine/scripts/hailo_compile_worker.py",
) -> dict[str, str]:
    """Stubbed subprocess bridge to isolate Hailo DFC dependencies from qaas_engine."""
    py_bin = Path(hailo_python)
    script = Path(worker_script)
    if not py_bin.exists() or not script.exists():
        return {
            "status": "skipped",
            "reason": "hailo_venv or worker script not configured yet",
            "hef_path": str(out_hef_path),
        }

    proc = subprocess.run(
        [str(py_bin), str(script), "--onnx", str(onnx_path), "--out", str(out_hef_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "status": "ok" if proc.returncode == 0 else "error",
        "returncode": str(proc.returncode),
        "stdout": proc.stdout[-1000:],
        "stderr": proc.stderr[-1000:],
    }

