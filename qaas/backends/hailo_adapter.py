from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "1.0"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_hailo_python(hailo_python: str | Path | None) -> Path:
    if hailo_python:
        return Path(hailo_python)
    env_val = os.environ.get("HAILO_VENV_PYTHON")
    if env_val:
        return Path(env_val)
    return Path.home() / "hailo_ws" / "hailo_venv" / "bin" / "python"


def _resolve_worker_script(worker_script: str | Path | None) -> Path:
    if worker_script:
        return Path(worker_script)
    env_val = os.environ.get("HAILO_WORKER_SCRIPT")
    if env_val:
        return Path(env_val)
    return DEFAULT_REPO_ROOT / "scripts" / "hailo_compile_worker.py"


def _parse_worker_json(json_out: Path | None, stdout: str) -> dict[str, Any] | None:
    if json_out is not None and json_out.exists():
        try:
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload
        except (OSError, json.JSONDecodeError):
            pass
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                payload = json.loads(stripped)
                if isinstance(payload, dict):
                    return payload
            except json.JSONDecodeError:
                continue
    return None


def compile_hef_via_hailo_venv(
    onnx_path: str | Path,
    out_hef_path: str | Path,
    *,
    hailo_python: str | Path | None = None,
    worker_script: str | Path | None = None,
    calib_dir: str | Path | None = None,
    policy_path: str | Path | None = None,
    hw_arch: str | None = None,
    json_out_path: str | Path | None = None,
    timeout_s: int = 1800,
) -> dict[str, Any]:
    """Subprocess bridge isolating Hailo DFC compilation per docs/contracts/hailo_worker_contract.md."""
    in_onnx = Path(onnx_path)
    out_hef = Path(out_hef_path)
    json_out = Path(json_out_path) if json_out_path else None

    if not in_onnx.exists():
        return {
            "contract_version": CONTRACT_VERSION,
            "status": "error",
            "returncode": None,
            "elapsed_s": 0.0,
            "hef_path": str(out_hef),
            "hef_size_mb": None,
            "compiler_version": None,
            "error_stage": "io",
            "error_message": f"Input ONNX file not found: {in_onnx}",
            "stdout_tail": "",
            "stderr_tail": "",
        }

    py_bin = _resolve_hailo_python(hailo_python)
    script = _resolve_worker_script(worker_script)
    if not py_bin.exists() or not script.exists():
        return {
            "contract_version": CONTRACT_VERSION,
            "status": "skipped",
            "returncode": None,
            "elapsed_s": 0.0,
            "hef_path": str(out_hef),
            "hef_size_mb": None,
            "compiler_version": None,
            "error_stage": None,
            "error_message": "hailo_venv or worker script not configured yet",
            "stdout_tail": "",
            "stderr_tail": "",
        }

    cmd = [str(py_bin), str(script), "--onnx", str(in_onnx), "--out", str(out_hef)]
    if calib_dir is not None:
        cmd.extend(["--calib-dir", str(calib_dir)])
    if policy_path is not None:
        cmd.extend(["--policy", str(policy_path)])
    if hw_arch is not None:
        cmd.extend(["--hw-arch", hw_arch])
    if json_out is not None:
        cmd.extend(["--json-out", str(json_out)])

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.perf_counter() - t0, 3)
        stdout_s = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr_s = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        return {
            "contract_version": CONTRACT_VERSION,
            "status": "error",
            "returncode": None,
            "elapsed_s": elapsed,
            "hef_path": str(out_hef),
            "hef_size_mb": None,
            "compiler_version": None,
            "error_stage": "timeout",
            "error_message": f"Worker exceeded timeout of {timeout_s}s",
            "stdout_tail": stdout_s[-1000:],
            "stderr_tail": stderr_s[-1000:],
        }

    elapsed = round(time.perf_counter() - t0, 3)
    worker_payload = _parse_worker_json(json_out, proc.stdout)
    hef_exists = out_hef.exists()
    hef_size_mb = round(out_hef.stat().st_size / (1024 * 1024), 3) if hef_exists else None

    result: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "status": "ok" if (proc.returncode == 0 and hef_exists) else "error",
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "hef_path": str(out_hef),
        "hef_size_mb": hef_size_mb,
        "compiler_version": None,
        "error_stage": None if (proc.returncode == 0 and hef_exists) else ("io" if proc.returncode == 0 else "compile"),
        "error_message": (
            None
            if (proc.returncode == 0 and hef_exists)
            else (
                f"Worker exited 0 but expected HEF missing: {out_hef}"
                if proc.returncode == 0
                else f"Worker exited with code {proc.returncode}"
            )
        ),
        "stdout_tail": proc.stdout[-1000:],
        "stderr_tail": proc.stderr[-1000:],
    }
    if worker_payload:
        for key in ("compiler_version", "error_stage", "error_message", "status", "hef_size_mb"):
            if key in worker_payload and worker_payload[key] is not None:
                result[key] = worker_payload[key]
        if proc.returncode == 0 and not hef_exists:
            result["status"] = "error"
            result["error_stage"] = "io"
            result["error_message"] = f"Worker exited 0 but expected HEF missing: {out_hef}"
    return result

