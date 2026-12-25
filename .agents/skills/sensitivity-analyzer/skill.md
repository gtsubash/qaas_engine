---
name: sensitivity-analyzer
description: Analyzes, hardens, and adds features to qaas/quant/sensitivity.py for ONNX QDQ sensitivity scoring on CPU ONNX Runtime, coordinating with qaas/quant/policy.py and qaas/report/schema.py using contract-first edits and WSL2 .venv verification.
---

# Sensitivity Analyzer

## Scope
- **Primary file:** `qaas/quant/sensitivity.py`
- **Contracts:** `docs/contracts/sensitivity_contract.md`, `pyproject.toml`
- **Adjacent modules:** `qaas/quant/policy.py`, `qaas/quant/calib.py`, `qaas/report/schema.py`, `qaas/cli.py`, `tests/test_sensitivity*.py`
- **Target boundary:** CPU `onnxruntime` QDQ drift analysis only. Keep `qaas/backends/hailo_adapter.py` and NPU/DFC `.hef` assumptions out of `score_layer_sensitivity()`.

## Working Rules
1. **Audit first:** Inspect graph augmentation, `QuantizeLinear`/`DequantizeLinear` provenance, tensor dtype/shape guards, and session input filtering before editing.
2. **Preserve contracts:** Keep `score_layer_sensitivity()` returning a list of dicts with `tensor`, `cosine_drift`, and `mse` (plus optional provenance keys). Put new summary/unmapped counts in a separate helper or sidecar artifact rather than breaking `qaas run` or `policy.py`.
3. **Topology-safe matching:** Prefer exact tensor match and `dq_trace`. Restrict positional fallback to verified linear chains; log warnings or record unmapped tensors instead of guessing on `Concat`, `Add`, residual, or DFL branches.
4. **Clean temp state:** Always remove `work_dir/_sensitivity_tmp` in a `finally` block.
5. **Verify in `.venv`:** Run `py_compile` and targeted tests before finishing.

## Verification Commands
```bash
cd ~/qaas_engine
.venv/bin/python -m py_compile qaas/quant/sensitivity.py qaas/quant/policy.py qaas/report/schema.py
.venv/bin/python -m pytest -q tests/test_sensitivity*.py

