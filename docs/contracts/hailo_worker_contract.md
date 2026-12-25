# Hailo Worker IPC Contract

- **Contract version:** `1.0`
- **Scope:** Subprocess boundary between `qaas/backends/hailo_adapter.py` and an isolated Hailo DFC Python environment (`hailo_compile_worker.py`).
- **Isolation invariant:** `qaas/quant/sensitivity.py`, `qaas/quant/policy.py`, `qaas/report/schema.py`, and `qaas/cli.py` must not import Hailo/DFC packages or assume `.hef` artifacts.

## Worker Resolution

1. Explicit `hailo_python` argument → `HAILO_VENV_PYTHON` env var → `~/hailo_ws/hailo_venv/bin/python`.
2. Explicit `worker_script` argument → `HAILO_WORKER_SCRIPT` env var → `<repo_root>/scripts/hailo_compile_worker.py`.
3. If either resolved path does not exist, the adapter returns `status: "skipped"` without spawning a subprocess.

## Worker CLI Arguments

| Argument | Required | Description |
|---|---|---|
| `--onnx <path>` | Yes | Input ONNX model path (validated to exist by adapter) |
| `--out <path>` | Yes | Target `.hef` output file path |
| `--calib-dir <path>` | No | Optional directory of calibration images |
| `--policy <path>` | No | Optional `policy.json` path |
| `--hw-arch <name>` | No | Optional target arch (e.g., `hailo8`, `hailo8l`) |
| `--json-out <path>` | No | Optional path where worker writes the structured JSON result |

## JSON Result Schema

The adapter parses JSON from `--json-out` (if present) or the last non-empty JSON line of `stdout`, falling back to subprocess exit status when no JSON is emitted.

```json
{
  "contract_version": "1.0",
  "status": "ok | error | skipped",
  "returncode": 0,
  "elapsed_s": 12.345,
  "hef_path": "/abs/path/to/model.hef",
  "hef_size_mb": 4.21,
  "compiler_version": "3.x.y",
  "error_stage": "parse | optimize | compile | allocate | io | timeout | null",
  "error_message": null,
  "stdout_tail": "...",
  "stderr_tail": "..."
}
```

### Status & Error Guarantees

- Missing `onnx_path` returns `status: "error"`, `error_stage: "io"`, without invoking the worker.
- Missing `hailo_python` or `worker_script` returns `status: "skipped"`, `error_stage: null`.
- Exceeding `timeout_s` (default `1800`) terminates the worker and returns `status: "error"`, `error_stage: "timeout"`.
- Exit code `0` with a missing `--out` file is reported as `status: "error"`, `error_stage: "io"`.
