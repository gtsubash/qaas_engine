# `qaas_engine` Architectural & Code Review

- **Date:** 2026-12-25
- **Commit Reviewed:** `7426688` (`main` / `origin/main` — *Harden sensitivity analyzer, QDQ diagnostics, and tests*)
- **Mode:** Read-only review (no source files, tests, models, or run artifacts modified)
- **Contract / Skill References:**
  - [sensitivity_contract.md](../contracts/sensitivity_contract.md)
  - [skill.md](../../.agents/skills/sensitivity-analyzer/skill.md)
- **Primary Files Reviewed:**
  - [sensitivity.py](../../qaas/quant/sensitivity.py) (744 lines)
  - [policy.py](../../qaas/quant/policy.py) (54 lines)
  - [ort_runner.py](../../qaas/backends/ort_runner.py) (57 lines)
  - [schema.py](../../qaas/report/schema.py) (64 lines)
  - [cli.py](../../qaas/cli.py) (99 lines)
  - [test_sensitivity_mapping.py](../../tests/test_sensitivity_mapping.py) (322 lines)
  - Adjacent modules: [graph_info.py](../../qaas/analyzer/graph_info.py), [calib.py](../../qaas/quant/calib.py), [base.py](../../qaas/backends/base.py), [hailo_adapter.py](../../qaas/backends/hailo_adapter.py), [agy_sensitivity.sh](../../scripts/agy_sensitivity.sh), [pyproject.toml](../../pyproject.toml)

---

## Executive Summary & Verification Snapshot

`qaas_engine` has a clean, well-bounded core for CPU ONNX Runtime QDQ sensitivity analysis: `qaas/quant/sensitivity.py` is properly decoupled from backend/Hailo assumptions, enforces topology-aware matching with explicit `branched_positional_blocked` safety, cleans up `_sensitivity_tmp` in `finally`, and passes all 10 unit tests.

The highest-risk gaps before running `models/yolo11n.onnx` and integrating a Hailo DFC worker are: (1) a **confirmed fusion-breaking exclusion bug in `policy.py`** (reproduced empirically in `runs/chain/model_mixed.onnx`), (2) **sensitivity scoring edge cases** (all-zero tensors scoring `cosine_drift=1.0`, partial-batch `NaN`/mismatches silently dropped, rounding before sorting), (3) **missing `pytest` in `.venv`** despite skill/script references, (4) **`yolo11n.onnx` readiness gaps** (empty `calib_imgs/`, dynamic batch dim fallback bug, memory/double-calibration overhead, default MinMax per-tensor PTQ), and (5) **WSL2 CPU benchmark noise** (`p99` spikes up to 19x `p50`).

| Check | Result |
|---|---|
| Environment | Python `3.14.4`, `onnx==1.24.0`, `onnxruntime==1.32.0`, 8 CPUs, providers `['AzureExecutionProvider', 'CPUExecutionProvider']` |
| `unittest` | `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest -v tests/test_sensitivity_mapping.py` → **10/10 OK** (0.421s) |
| `pytest` | `.venv/bin/python -m pytest` → **fails** (`No module named pytest`); called by [skill.md](../../.agents/skills/sensitivity-analyzer/skill.md#L25) and [agy_sensitivity.sh](../../scripts/agy_sensitivity.sh#L13) |
| `models/yolo11n.onnx` | IR 8, opset 17, 320 named nodes (0 unnamed, 0 name collisions), 196 initializers (181 float32, 15 int64), static input `[1, 3, 640, 640]`, output `output0 [1, 84, 8400]`, 0 `Constant` nodes, 77 SiLU (`Sigmoid`+`Mul`) patterns, `Resize` flagged risky, 331 unique node outputs (**263.3 MB FP32/batch**; 661 raw `value_info` entries after `infer_shapes`) |

### Top Findings by Priority

| Priority | Area | Finding |
|---|---|---|
| **P0** | [policy.py](../../qaas/quant/policy.py#L29-L38) | Excludes fused activation node (`relu_stem`) instead of quantized compute op (`conv_stem`), breaking fusion and adding Q/DQ nodes in `runs/chain/model_mixed.onnx` |
| **P0** | [sensitivity.py](../../qaas/quant/sensitivity.py#L364-L368) | All-zero tensors yield `cos=0.0` → `cosine_drift=1.0` even when `mse=0.0` |
| **P0** | [sensitivity.py](../../qaas/quant/sensitivity.py#L682-L699) | Partial-batch `non_finite` / shape / dtype errors silently dropped when another batch succeeds |
| **P0** | [policy.py](../../qaas/quant/policy.py#L37-L38) | `top_k_exclude=0` appends 1 node before breaking |
| **P0** | Tooling | `pytest` missing from `.venv` while referenced by `skill.md` and `scripts/agy_sensitivity.sh` |
| **P1** | [cli.py](../../qaas/cli.py#L46) / [ort_runner.py](../../qaas/backends/ort_runner.py#L28-L30) | Dynamic dim fallbacks set batch dim to `640` in `cli.py` and spatial dims to `1` in `ort_runner.py` |
| **P1** | [base.py](../../qaas/backends/base.py#L21) / [ort_runner.py](../../qaas/backends/ort_runner.py#L15-L21) | `TargetBackend.benchmark` and `OrtRunner.benchmark` positional signatures disagree |
| **P1** | [calib.py](../../qaas/quant/calib.py#L43-L46) | Empty `calib_imgs/` silently falls back to `min(max_samples, 16)` random uniform frames |
| **P1** | [ort_runner.py](../../qaas/backends/ort_runner.py#L15-L56) | No thread pinning, GC control, or extra stats; 25–30 runs produce 12x–19x `p99` spikes on WSL2 |
| **P1** | [schema.py](../../qaas/report/schema.py#L11-L63) | Report omits `sensitivity_diagnostics.json`, provenance, calibration source, and env metadata |
| **P2** | [hailo_adapter.py](../../qaas/backends/hailo_adapter.py#L10-L28) | Hardcodes `/home/user/...` instead of `/home/gtsub/...` (or env config) and lacks subprocess `timeout` |

---

## 1. What the Implementation Does (End-to-End Flow)

[cli.py](../../qaas/cli.py) exposes two Typer commands:

- **`qaas analyze <model>`** ([cli.py#L25-L28](../../qaas/cli.py#L25-L28)): calls [`analyze_onnx`](../../qaas/analyzer/graph_info.py#L21-L79), runs `onnx.checker.check_model` and `shape_inference.infer_shapes`, computes size/opsets/weight bytes/input shapes/dynamic flags/top 12 ops/`RISKY_OPS`, and prints JSON.
- **`qaas run <model> <calib_dir>`** ([cli.py#L32-L95](../../qaas/cli.py#L32-L95)): executes the full FP32 → INT8 PTQ → sensitivity → policy → mixed-precision → benchmark → diff report pipeline.

```mermaid
flowchart LR
    A["FP32 ONNX model"] --> B["analyze_onnx\n(graph_info.py)"]
    A --> C["load_calib_batches\n(calib.py)"]
    C --> D["quantize_static\n(INT8 QDQ)"]
    D --> E["model_int8.onnx"]
    A --> F["analyze_layer_sensitivity\n(sensitivity.py, ORT_DISABLE_ALL)"]
    E --> F
    C --> F
    F --> G["sensitivity_diagnostics.json"]
    F --> H["build_mixed_precision_policy\n(policy.py)"]
    H --> I["policy.json"]
    I --> J["quantize_static\n(nodes_to_exclude)"]
    C --> J
    J --> K["model_mixed.onnx"]
    A --> L["OrtRunner.benchmark\n(ort_runner.py)"]
    E --> L
    K --> L
    B --> M["write_diff_report\n(report/schema.py)"]
    I --> M
    L --> M
    M --> N["report.json + report.md"]
    E -. "decoupled subprocess bridge" .-> O["hailo_adapter.py\n(stubbed, not called by run)"]
```

### Artifacts Produced by `qaas run`

| Artifact | Producer | Notes |
|---|---|---|
| `model_int8.onnx` | `quantize_static` ([cli.py#L50-L57](../../qaas/cli.py#L50-L57)) | `QuantFormat.QDQ`, `QUInt8` activations, `QInt8` weights, default `MinMax` per-tensor |
| `sensitivity_diagnostics.json` | [`analyze_layer_sensitivity`](../../qaas/quant/sensitivity.py#L585-L732) | Topology summary, matched/unmapped/skipped counts, ignored tensor groups |
| `policy.json` | [`build_mixed_precision_policy`](../../qaas/quant/policy.py#L10-L49) | `excluded_nodes` and `top_sensitive_tensors` (truncated to `top_k_exclude`) |
| `model_mixed.onnx` | `quantize_static` ([cli.py#L67-L75](../../qaas/cli.py#L67-L75)) | Re-quantized with `nodes_to_exclude=policy["excluded_nodes"]` (no calibration cache) |
| `report.json`, `report.md` | [`write_diff_report`](../../qaas/report/schema.py#L11-L63) | Graph info, 3 benchmark structs, policy (diagnostics not embedded) |

`qaas/backends/hailo_adapter.py` ([hailo_adapter.py#L7-L34](../../qaas/backends/hailo_adapter.py#L7-L34)) is isolated as a subprocess bridge and never imported by `sensitivity.py` or `cli.py`.

---

## 2. How It Does It (Algorithms & Design)

### 2.1 Graph Augmentation & ORT Execution

- [`_collect_known_types`](../../qaas/quant/sensitivity.py#L40-L63) gathers element types from initializers, `input`/`value_info`/`output`, `Constant` node `value` attributes, and infers `DequantizeLinear` output dtypes from their `scale` tensor when absent.
- [`_augment_model_with_outputs`](../../qaas/quant/sensitivity.py#L300-L338) clones the model, runs `shape_inference.infer_shapes` (falling back to the raw copy on exception), and appends every numeric intermediate tensor not already in `graph.output` while preserving existing graph outputs:
  - FP32 graph skips `{"Constant"}`.
  - Quantized graph skips `{"Constant", "QuantizeLinear"}`.
- Augmented models are written to `work_dir/_sensitivity_tmp` ([sensitivity.py#L617-L619](../../qaas/quant/sensitivity.py#L617-L619)) and always deleted in `finally`.
- Sessions run on `CPUExecutionProvider` with `GraphOptimizationLevel.ORT_DISABLE_ALL` so QDQ nodes are not fused away during measurement. Feeds are filtered to each session's declared input names ([sensitivity.py#L673-L674](../../qaas/quant/sensitivity.py#L673-L674)).

### 2.2 Producer/Consumer Mapping & Linearity Classification

- [`_build_tensor_topology`](../../qaas/quant/sensitivity.py#L66-L229) computes canonical node labels (`node.name or f"{node.op_type}_{idx}"`).
  - For the quantized graph (`transparent_qdq=True`), producer tracing walks backwards through `QuantizeLinear`/`DequantizeLinear` via `node.input[0]`, and consumer tracing performs BFS forward through QDQ nodes to collect real compute consumers.
  - Initializers and `Constant` outputs are excluded from data-edge tracking and `fan_in_gt1` counts.
  - `is_linear_chain` is `True` only when all six conditions hold: `len(data_inputs) == 1`, `len(graph_outputs) == 1`, `fan_out_gt1_tensors == 0`, `fan_in_gt1_nodes == 0`, `multi_output_nodes == 0`, and `branch_ops == []` (`BRANCH_OPS = {"Concat", "Add", "Split", "Slice", "Sub"}`).

### 2.3 QDQ Tracing & 3-Tier Tensor Matching

- [`_analyze_quant_qdq`](../../qaas/quant/sensitivity.py#L243-L297) maps each `DequantizeLinear` output one hop back across `QuantizeLinear` (`orig_tensor = q_input_by_out.get(dq_in, dq_in)` at [line 277](../../qaas/quant/sensitivity.py#L277)) and assigns each DQ output one of four roles: `weight_dq`, `graph_input_dq`, `graph_output_dq`, or `activation_dq`. It also builds `pre_q_to_dq_outs` to defer pre-Q tensors when a post-QDQ activation DQ exists.
- [`_match_tensors`](../../qaas/quant/sensitivity.py#L412-L582) runs a 3-tier matching cascade:

```mermaid
flowchart TD
    S["Candidate FP32 & Quant\nSession Outputs"] --> P1["Pass 1: exact\n(skip q_output, weight_dq,\ngraph_input_dq, pre-Q w/ active DQ)"]
    P1 --> P2["Pass 2: dq_trace\n(activation_dq / graph_output_dq\nvia dq_to_orig)"]
    P2 --> C{"pairs_spec empty?"}
    C -- "No" --> U["Classify unmapped tensors\n(fused_or_missing / duplicate_target /\nno_match / non_numeric_or_unknown_type)"]
    C -- "Yes" --> L{"both graphs\nis_linear_chain?"}
    L -- "Yes" --> P3["Pass 3: linear_positional\n(zip node outputs in declaration order)"]
    L -- "No" --> B["Log WARNING;\npositional_fallback_blocked=True;\ntag unmapped branched_positional_blocked"]
    P3 --> U
    B --> U
    U --> M["Score up to 8 probe batches\nin float64 (shape/dtype/finite guards)"]
    M --> R["Sort by (cosine_drift, mse) desc"]
```

- [`_is_fused_or_missing`](../../qaas/quant/sensitivity.py#L371-L395) runs a BFS forward through FP32 consumers absent from the quantized graph; if any downstream FP32 output tensor matched, the unmapped tensor is tagged `fused_or_missing` (verified on `c1` in `chain_conv.onnx`).
- Drift metrics ([sensitivity.py#L689-L725](../../qaas/quant/sensitivity.py#L689-L725)) evaluate up to 8 probe batches (`batches[:min(len(batches), 8)]`), guard equal shapes, numeric dtypes, and finiteness, average `1.0 - cosine_similarity` and `mse` across valid batches, round to 6 decimals, and sort descending by `(cosine_drift, mse)`.

### 2.4 Policy Generation, Benchmarking & Reporting

- [`build_mixed_precision_policy`](../../qaas/quant/policy.py#L10-L49) loads the FP32 model to build `real_node_names` (non-empty `node.name` only) and `tensor_to_node` (preventing synthetic labels like `"Conv_0"` from leaking into `excluded_nodes`). It prefers `row["producer_node"]` if real, else `tensor_to_node.get(row["tensor"])`, deduplicates, and stops at `top_k_exclude`.
- [`OrtRunner.benchmark`](../../qaas/backends/ort_runner.py#L15-L56) creates a default `CPUExecutionProvider` session, synthesizes deterministic inputs (`default_rng(123)`), executes `warmup` iterations (default 5), times `runs` iterations (default 30; CLI passes 25) via `time.perf_counter()`, and returns `BenchmarkResult(p50_ms, p99_ms, artifact_mb, ...)`.
- [`write_diff_report`](../../qaas/report/schema.py#L11-L63) writes `report.json` and `report.md` with graph info, three benchmark dicts, and `policy["excluded_nodes"]`.

---

## 3. Concrete Improvement Points

### 3.1 Bugs & Semantic Correctness

1. **CRITICAL — `policy.py` excludes fused activation nodes instead of quantized compute ops (empirically verified):**
   - In `runs/chain/model_int8.onnx`, `conv_stem` + `relu_stem` fuse so `r1` has `producer_node = "relu_stem"` and `quant_producer_node = "conv_stem"`.
   - [policy.py#L29-L33](../../qaas/quant/policy.py#L29-L33) selects `producer_node` (`"relu_stem"`), producing `excluded_nodes: ["relu_stem"]`.
   - Inspecting `runs/chain/model_mixed.onnx` shows that excluding `relu_stem` **broke `Conv+Relu` fusion**, left **both `conv_stem` and `conv_head` quantized**, and **inserted an extra `Q/DQ` pair on `c1`** (node count increased **10 → 13**; artifact size increased **0.004 MB → 0.005 MB**; see [Appendix A](#appendix-a-runschain-fusion-regression)).
   - On `yolo11n.onnx`, excluding non-Conv/layout/activation nodes (`Sigmoid`, `Mul`, `Concat`, `Add`, `Reshape`, `Transpose`) risks the same regression.
2. **All-zero tensors falsely rank as maximum drift (`cosine_drift = 1.0`):**
   - [`_cosine_similarity`](../../qaas/quant/sensitivity.py#L364-L368) computes `np.dot(va, vb) / (norm(va) * norm(vb) + 1e-12)`. For two all-zero tensors (e.g., dead activations or zero padding), `cos = 0.0` → `cosine_drift = 1.0` despite `mse = 0.0`, pinning exact matches to the top of the sensitivity ranking.
3. **Partial-batch `non_finite` / shape / dtype mismatches silently dropped:**
   - At [sensitivity.py#L682-L699](../../qaas/quant/sensitivity.py#L682-L699), if batch 0 succeeds and batch 1 produces `NaN`, `skipped_reasons.setdefault(pair, "non_finite")` is set, but because `samples` is non-empty from batch 0, the pair is scored on batch 0 only and never appears in `skipped_pairs` or warnings.
4. **Rounding before sorting + unclamped cosine:**
   - `cosine_drift` and `mse` are rounded to 6 decimals ([sensitivity.py#L714-L715](../../qaas/quant/sensitivity.py#L714-L715)) *before* `ranked.sort(...)` ([line 725](../../qaas/quant/sensitivity.py#L725)), collapsing sub-`1e-6` differences into arbitrary insertion-order ties. Unclamped `cos` can exceed `1.0` in float64, yielding `-0.0` drift.
5. **`top_k_exclude=0` off-by-one:**
   - [policy.py#L37-L38](../../qaas/quant/policy.py#L37-L38) checks `if len(excluded_nodes) >= top_k_exclude: break` *after* appending, so `top_k_exclude=0` still excludes 1 node.
6. **Dynamic shape fallback bugs:**
   - [cli.py#L46](../../qaas/cli.py#L46) replaces *every* dynamic dim (including batch dim `0`) with `640` (would attempt `[640, 3, 640, 640]`).
   - [ort_runner.py#L28-L30](../../qaas/backends/ort_runner.py#L28-L30) replaces every dynamic dim with `1` (benchmarks dynamic spatial inputs at `1x1`).
7. **`TargetBackend` / `OrtRunner` signature mismatch:**
   - [`TargetBackend.benchmark`](../../qaas/backends/base.py#L21) takes `(model_path, runs=30, warmup=5)`, while [`OrtRunner.benchmark`](../../qaas/backends/ort_runner.py#L15-L21) inserts `precision_mode="FP32"` before `runs`. Positional protocol calls pass `runs` into `precision_mode`.
8. **Silent `calib_dir` random fallback capped at 16:**
   - `calib_imgs/` is empty and `cli.py` does not require `exists=True`. [`load_calib_batches`](../../qaas/quant/calib.py#L43-L46) silently replaces empty/missing dirs with `min(max_samples, 16)` uniform random `[0, 1)` frames (ignoring `--samples 32`) with no warning and no metadata flag.
9. **Wrong user path & missing timeout in `hailo_adapter.py`:**
   - [hailo_adapter.py#L10-L11](../../qaas/backends/hailo_adapter.py#L10-L11) hardcodes `/home/user/...` instead of `/home/gtsub/...` (or env/config), lacks a `timeout` on `subprocess.run` ([line 23](../../qaas/backends/hailo_adapter.py#L23)), and does not validate `onnx_path` or `out_hef_path` existence.

### 3.2 Multi-Branch / `yolo11n.onnx` Fragility & Performance

- **Peak activation memory:** `yolo11n.onnx` has 331 unique node outputs totaling **263.3 MB FP32/batch** (661 `value_info` entries after `infer_shapes`, indicating duplicate `value_info` entries). Running FP32 and QDQ sessions simultaneously holds **~526.6 MB** of outputs per batch, plus two extra full `float64` allocations per tensor in [`_cosine_similarity`](../../qaas/quant/sensitivity.py#L364-L368) and [diff calculation](../../qaas/quant/sensitivity.py#L690). Single-pass `float64` norm/dot/MSE or chunked output fetches will cut peak RAM.
- **Default PTQ config & double calibration:** [cli.py#L50-L75](../../qaas/cli.py#L50-L75) calls `quantize_static` twice with default `per_channel=False`, `calibrate_method=MinMax`, no `calibration_cache_path`, and no `extra_options`/`op_types_to_quantize` controls. YOLO11n contains 77 SiLU (`Sigmoid`+`Mul`), 2 `Softmax`, 2 `MatMul`, 2 `Resize`, and 1 `Div`—default per-tensor MinMax PTQ can cause severe drift on these ops, and calibration runs twice.
- **`duplicate_target` order dependence:** When one `Q` output feeds multiple `DQ` nodes on multi-branch `Concat`/`Add`/`Split` consumers, Pass 2 ([sensitivity.py#L473-L475](../../qaas/quant/sensitivity.py#L473-L475)) keeps whichever `dq_out` appears first in `quant_out_names` and drops the rest as `duplicate_target`.
- **Single-hop QDQ tracing:** [`_analyze_quant_qdq`](../../qaas/quant/sensitivity.py#L277) traces only one `Q -> DQ` hop.
- **`BRANCH_OPS` constant-bias sensitivity:** Checking `node.op_type in BRANCH_OPS` without checking data-input count can classify a linear chain with constant bias `Add`/`Sub` as branched (harmless on `yolo11n.onnx`, which is genuinely multi-branch).
- **`branched_positional_blocked` masking:** At [sensitivity.py#L526-L546](../../qaas/quant/sensitivity.py#L526-L546), when `pairs_spec` is empty on a branched graph, every unmapped tensor is tagged `branched_positional_blocked` without checking `fused_or_missing`.
- **Repeated `onnx.load`:** `qaas run` loads the FP32 model 4 times (`graph_info`, `analyze_layer_sensitivity`, `policy`, plus ORT).
- **Concurrent `_sensitivity_tmp` race:** Parallel runs sharing the same `out_dir` will clobber `work_dir/_sensitivity_tmp`.

### 3.3 WSL2 Benchmarking Noise ([ort_runner.py](../../qaas/backends/ort_runner.py))

Observed latency numbers from `runs/chain/report.md` show severe tail jitter at `runs=25, warmup=5`:

| Variant | p50 (ms) | p99 (ms) | p99 / p50 | Size (MB) |
|---|---:|---:|---:|---:|
| FP32 | 0.227 | 4.266 | **18.8x** | 0.011 |
| INT8 PTQ | 0.391 | 4.819 | **12.3x** | 0.004 |
| Mixed Precision | 0.241 | 0.453 | 1.9x | 0.005 |

- At 25 samples, `np.percentile(arr, 99)` ([ort_runner.py#L53](../../qaas/backends/ort_runner.py#L53)) is essentially the single worst outlier.
- Missing `SessionOptions` thread pinning (`intra_op_num_threads`, `inter_op_num_threads`), `gc.collect()` before timing, extra distribution stats (`min`/`mean`/`std`/`p95`/IQR), and run metadata (`runs`, `warmup`, ORT version, CPU count, thread settings).
- `rng.integers(0, 255, dtype=np.uint8)` ([line 34](../../qaas/backends/ort_runner.py#L34)) excludes `255` (`high` is exclusive).
- Non-`float16`/`uint8` inputs (e.g., `int64`, `bool`, `bfloat16`) silently fall through to `float32`.

### 3.4 Error Handling, Observability & Test Gaps

- [cli.py#L45](../../qaas/cli.py#L45) assumes `sess.get_inputs()[0]` exists and ignores extra inputs; could reuse `info["inputs"]` from `analyze_onnx` instead of opening an extra ORT session.
- `cli.py` discards sensitivity rows beyond `top_k_exclude`, does not validate `top_k_exclude >= 0`, configures no logging handler, and never re-scores `model_mixed.onnx` to verify whether exclusions actually reduced output drift.
- [schema.py](../../qaas/report/schema.py#L11-L63) omits `sensitivity_diagnostics.json`, row provenance (`quant_tensor`, `match_source`, `quant_producer_node`, drift/MSE), calibration source (`real` vs `synthetic`), and environment metadata. Also assumes required keys exist without validation.
- [calib.py](../../qaas/quant/calib.py#L34-L47) has no `try/except` around `Image.open`, crashes on non-4D or non-1/3-channel tensors, and uses stretch resize rather than letterbox preprocessing.
- Missing unit tests in [test_sensitivity_mapping.py](../../tests/test_sensitivity_mapping.py): all-zero tensors, partial-batch `NaN`, `duplicate_target`, `Split`/multi-output matching, `policy.py` with `top_k_exclude=0` and fused nodes, `OrtRunner` protocol conformance, `cli.py`, and `report/schema.py`. Also `test_dtype_shape_non_finite_guards` attaches unused `zero` and `nan_arr` initializers to `fp32_model`, emitting ORT warnings.

### 3.5 Unused, Duplicate & Stray Files / Dead Code

- **`qaas/reports/__init__.py`:** Empty duplicate package beside `qaas/report/` (only contains `__version__ = "0.1.0"`, still packaged by `include = ["qaas*"]` in [pyproject.toml#L24](../../pyproject.toml#L24)).
- **Empty stray directories at repo root:** `backends/`, `report/`, `~p/` (plus `docs/reports/`, now used by this review).
- **Stale run artifacts (gitignored via `runs/` in [`.gitignore`](../../.gitignore)):** `runs/smoke/` and `runs/chain/` predate the current `sensitivity.py` (no `sensitivity_diagnostics.json`, no provenance fields in `policy.json`, `runs/smoke/policy.json` has `excluded_nodes: []`).
- **Dead code:**
  - [`_build_dq_to_producer_map`](../../qaas/quant/sensitivity.py#L358-L361) is unused anywhere.
  - Lines 326–329 in [`_augment_model_with_outputs`](../../qaas/quant/sensitivity.py#L326-L329) (`if out_name in existing_outputs:`) are unreachable because `seen_candidates` is seeded with `existing_outputs` at [line 317](../../qaas/quant/sensitivity.py#L317).
  - `from typing import Optional` in [cli.py#L5](../../qaas/cli.py#L5) is unused.
- **`models/.export_venv/`:** Already gitignored via `.export_venv/` in [`.gitignore`](../../.gitignore), though worth relocating out of `models/` for cleanliness.

---

## 4. Prioritized Next Steps

| Priority | Action | Concrete Target |
|---|---|---|
| **P0** | Fix sensitivity & policy correctness bugs | Guard all-zero cosine drift, clamp `cos` to `[-1, 1]`, sort unrounded floats, single-pass `float64` metrics, surface partial-batch errors in `diagnostics`, fix `top_k_exclude <= 0`, choose fused-node exclusion policy (`quant_producer_node` / op-type filter) |
| **P0** | Add regression tests & remove dead code | Cover zero tensors, partial-batch `NaN`, `duplicate_target`, `Split`, `top_k_exclude=0`, fused-node policy; delete `_build_dq_to_producer_map`, unreachable branch, unused `Optional` |
| **P0** | Align test tooling & clean duplicates | Install `pytest` in `.venv` (plus `[project.optional-dependencies] dev`) or switch `skill.md` and `scripts/agy_sensitivity.sh` to `unittest`; remove `qaas/reports/` and empty stray root dirs (`~p/`, `report/`, `backends/`) |
| **P1** | Prepare `cli.py` & `calib.py` for `yolo11n.onnx` | Populate `calib_imgs/`, warn/tag `calibration_source`, fix dynamic batch dim (`0 -> 1`), reuse `info["inputs"]`, save full `sensitivity_rows.json`, enable `calibration_cache_path`, expose `--per-channel` / `--calibrate-method` / `--max-probe-batches`, add post-policy drift check on `model_mixed.onnx` |
| **P1** | Upgrade `report/schema.py` | Embed/link `sensitivity_diagnostics.json` summary, provenance fields, calibration source, and environment metadata |
| **P1** | Harden `OrtRunner` for WSL2 | Align `TargetBackend` signature, pin threads, `gc.collect()`, raise defaults (`warmup=15, runs=100`), record `min`/`mean`/`std`/`p95`/IQR/ORT version/CPU count |
| **P2** | Run `yolo11n.onnx` baseline & refresh `runs/` | Audit `sensitivity_diagnostics.json`, peak RAM, SiLU/DFL/Concat/Resize drift, and verify `model_mixed.onnx` improves `output0` drift over `model_int8.onnx`; regenerate `smoke` and `chain` |
| **P2** | Isolate Hailo DFC compilation | Add `docs/contracts/hailo_worker_contract.md`, replace `/home/user/...` with env/config defaults, add `timeout` and input/output checks in `hailo_adapter.py`, keep `sensitivity.py` free of NPU assumptions |

---

## Appendix A: `runs/chain` Fusion Regression

Comparing `runs/chain/model_int8.onnx` (10 nodes, 0.004 MB) vs `runs/chain/model_mixed.onnx` (13 nodes, 0.005 MB, generated with `excluded_nodes: ["relu_stem"]`):

| Aspect | `model_int8.onnx` | `model_mixed.onnx` |
|---|---|---|
| `conv_stem` output | `r1` (`Relu` fused into `Conv`) | `c1` (fusion broken) |
| Extra Q/DQ inserted | none | `c1_QuantizeLinear`, `c1_DequantizeLinear` |
| `relu_stem` | fused / absent | present, unquantized, fed by `c1_DequantizeLinear_Output` |
| `r1` Q/DQ | present | still present (`r1_QuantizeLinear`, `r1_DequantizeLinear`) |
| `conv_stem`, `conv_head` weights | quantized (`w1_DequantizeLinear`, `w2_DequantizeLinear`) | still quantized |

## Appendix B: `models/yolo11n.onnx` Op & Initializer Profile

- **Op counts (320 total nodes):** `Conv: 88`, `Mul: 79` (77 fed by `Sigmoid` = SiLU), `Sigmoid: 78`, `Concat: 21`, `Add: 16`, `Reshape: 11`, `Split: 10` (all 10 multi-output), `MaxPool: 3`, `Transpose: 3`, `MatMul: 2`, `Softmax: 2`, `Resize: 2`, `Slice: 2`, `Sub: 2`, `Div: 1`.
- **Output head:** `output0 [1, 84, 8400]` produced by `/model.23/Concat_3` combining `/model.23/Mul_2` (box branch, scaled by float32 initializer `/model.23/Constant_15_output_0 [1, 8400]`) and `/model.23/Sigmoid` (class branch).
- **Topology flags (from `_build_tensor_topology`):** `is_linear_chain = False`, `fan_out_gt1_tensors = 115`, `fan_in_gt1_nodes = 116`, `multi_output_nodes = 10`.
- **Initializers:** 181 `FLOAT` (dtype 1), 15 `INT64` (dtype 7 — Split sizes, attention/DFL/head constants).
- **Unique node output activations:** 331 tensors, `69,021,600` elements = **263.3 MB FP32/batch** (~526.6 MB holding FP32 + QDQ outputs simultaneously).

## Appendix C: `sensitivity_contract.md` Compliance Matrix

| Contract Requirement | Status | Notes |
|---|---|---|
| Entry points (`score_layer_sensitivity`, `analyze_layer_sensitivity`) | Compliant | Implemented with backwards-compatible wrapper |
| Sorted by `(cosine_drift, mse)` desc | Partial | Rounded to 6 decimals before sorting; all-zero tensors inflate drift to `1.0` |
| Required & optional provenance keys | Compliant | All 9 keys populated in `ranked` rows |
| Diagnostics schema (`topology`, `summary`, unmapped, skipped, ignored) | Partial | Matches keys; `fan_out_gt1_tensors`/`fan_in_gt1_nodes`/`multi_output_nodes` are ints (contract wording doesn't specify int vs list) |
| Clean up `work_dir/_sensitivity_tmp` in `finally` | Compliant | Verified by `test_temp_dir_cleanup_on_exception` |
| Include existing `graph.output` tensors | Compliant | Verified by `test_smoke_conv_scores_graph_output` |
| Block positional fallback on non-linear graphs | Compliant | Logs warning and tags `branched_positional_blocked` |
| Filter feeds to session input names | Compliant | Verified by `test_feed_filtering` |
| Numeric dtype, equal shape, finite `float64` metric guards | Partial | Works when all batches fail; silently drops bad batches when >=1 batch succeeds |
| No backend/NPU/DFC assumptions in CPU analyzer | Compliant | `hailo_adapter.py` isolated as subprocess bridge |
