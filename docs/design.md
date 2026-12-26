# `qaas_engine` Design Document

Living technical design reference for `qaas_engine` (hardware-agnostic ONNX graph analysis, CPU ONNX Runtime QDQ sensitivity profiling, two-stage mixed-precision optimization, COCO mAP evaluation, and Hailo DFC IPC isolation).

For historical review snapshots, see [architecture_review.md](reports/architecture_review.md). For enforceable module invariants, see [sensitivity_contract.md](contracts/sensitivity_contract.md) and [hailo_worker_contract.md](contracts/hailo_worker_contract.md).

---

## 1. Design Goals & Boundaries

- **Target isolation:** All quantization analysis, sensitivity scoring, policy generation, optimization, and diff reporting run strictly on **CPU ONNX Runtime** (`CPUExecutionProvider`). Zero Hailo/NPU/DFC imports or assumptions exist in `qaas/quant/`, `qaas/report/`, or `qaas/cli.py`.
- **Isolated compiler boundary:** Hailo Dataflow Compiler (DFC) compilation runs in a separate Python virtual environment via subprocess IPC ([hailo_adapter.py](../qaas/backends/hailo_adapter.py)) under [hailo_worker_contract.md](contracts/hailo_worker_contract.md) (`1.0`).
- **Contract-first backwards compatibility:** `score_layer_sensitivity()` remains a thin wrapper returning ranked dicts with required keys `tensor`, `cosine_drift`, `mse`; additive metrics (`nmse`, `sqnr_db`) and provenance keys (`quant_tensor`, `match_source`, `producer_node`, `consumer_nodes`, `quant_producer_node`, `quant_consumer_nodes`) never break existing consumers.
- **Split hygiene & provenance:** Calibration images, preprocessing mode (`stretch_rgb_0_1` vs. `letterbox_rgb_0_1`), synthetic fallback flags, and runtime versions are recorded explicitly; COCO evaluation strictly excludes calibration `image_id` entries via manifest.

---

## 2. System Architecture

```mermaid
flowchart LR
    M["FP32 ONNX Model"] --> A["analyze_onnx (graph_info.py)"]
    M --> C["load_calib_batches_with_meta (calib.py)"]
    S["sample_calib.py"] -->|"calib_imgs/ + manifest"| C

    C --> R["qaas run (cli.py)"]
    C --> O["qaas optimize (cli.py)"]

    R --> Q1["quantize_static (model_int8.onnx)"]
    Q1 --> SA["analyze_layer_sensitivity (sensitivity.py)"]
    SA --> P["build_mixed_precision_policy (policy.py)"]
    P --> Q2["quantize_static (model_mixed.onnx)"]
    Q2 --> DR["compute_output_drift (sensitivity.py)"]
    Q2 --> B["OrtRunner.benchmark (ort_runner.py)"]
    DR --> REP["write_diff_report (schema.py v0.2)"]
    B --> REP
    REP --> OUT1["report.json + report.md + policy.json + diagnostics"]

    O --> OPT["optimize_qdq_model (optimizer.py)"]
    OPT --> OUT2["model_best.onnx + policy_best.json + sweep_results.json + optimization_report.md"]

    Q2 -.-> EV["eval_coco_map.py (held-out val2017)"]
    OUT2 -.-> EV
    M -.-> EV

    Q1 -. "IPC contract v1.0" .-> H["hailo_adapter.py (subprocess bridge)"]
```

---

## 3. Core Subsystems

### 3.1 Graph Inspection (`qaas/analyzer/graph_info.py`)
- Validates ONNX models via `onnx.checker.check_model` and attempts `shape_inference.infer_shapes`.
- Computes file size, IR version, opsets, initializer weight bytes, QDQ node count, input shapes/dynamic flags, top 12 op types, and `RISKY_OPS` (`Einsum`, `GridSample`, `NonMaxSuppression`, `Loop`, `If`, `ScatterND`, `Resize`).

### 3.2 Calibration & Preprocessing (`qaas/quant/calib.py`, `scripts/sample_calib.py`)
- `sample_calib.py` builds deterministic stratified `(brightness, density)` × COCO category calibration sets with 64-bit dHash deduplication, post-copy `PIL.Image.verify()`, and SHA-256 manifests (`runs/calib/calib_manifest.json`, `runs/calib/calib_sha256.txt`).
- `load_calib_batches_with_meta()` supports two RGB `[0, 1]` preprocessing modes:
  - `stretch_rgb_0_1` (default for backward compatibility).
  - `letterbox_rgb_0_1` via `letterbox_rgb()` (`--letterbox`, pad value `114`, aspect-ratio preserving).
- Validates 4D shapes and channel counts, handles unreadable images safely, and falls back to deterministic synthetic uniform `[0, 1)` frames with an explicit warning and `"calibration_source": "synthetic"` metadata when no images are present.

### 3.3 QDQ Sensitivity Profiling (`qaas/quant/sensitivity.py`)
- **Single-pass loading & cleanup:** Loads each ONNX proto once, writes augmented copies into `work_dir/_sensitivity_tmp`, and always removes temp files inside `finally`.
- **Safe augmentation:** Includes existing `graph.output` tensors (preventing dropped terminal outputs), skips `Constant` (and `QuantizeLinear` on quant graphs), and only appends known numeric tensor types (inferring `DequantizeLinear` outputs from `scale` dtype when shape inference stops early).
- **Topology & QDQ-transparent mapping:** `_build_tensor_topology(..., transparent_qdq=...)` maps tensors to canonical node labels (`node.name or f"{node.op_type}_{idx}"`), traces through Q/DQ hops when `transparent_qdq=True`, ignores initializer/weight-DQ/`Constant` inputs for fan-in counts, and classifies `is_linear_chain`.
- **QDQ role classification:** `_analyze_quant_qdq()` separates `weight_dq`, `graph_input_dq`, `graph_output_dq`, `activation_dq`, `q_output`, and `pre_q_matched` so diagnostics surface real unmapped activations rather than wrapper noise.
- **3-tier matching cascade:**
  1. `exact` — matching tensor names (defers pre-Q tensors when an active post-QDQ activation DQ exists so quantized error is measured accurately).
  2. `dq_trace` — traces `activation_dq` / `graph_output_dq` outputs back through `QuantizeLinear` to the FP32 tensor.
  3. `linear_positional` — enabled **only** when no exact/`dq_trace` matches exist **and** both FP32 and QDQ-stripped graphs satisfy `is_linear_chain == True`. Otherwise logs a warning and tags unmapped tensors with `branched_positional_blocked`.
- **Single-pass `float64` metrics:** Computes `cosine_drift` (clamped to `[-1, 1]`, zero-norm safe), `mse`, `nmse` (`mse / (var(fp32) + 1e-12)`), and `sqnr_db` (`10 * log10((mean(fp32^2) + 1e-12) / (mse + 1e-12))`, `100.0` for exact matches). Sorts on unrounded `ranking_metric` (`cosine` | `mse` | `nmse` | `sqnr`) before rounding to 6 decimals.
- **Runtime guards:** Filters feeds to declared session input names, skips mismatched shapes/non-numeric dtypes/non-finite outputs, and records partial-batch anomalies in `diagnostics["partial_batch_issues"]`.
- **Graph-output drift & YOLO head breakdown:** `compute_output_drift()` evaluates shared graph outputs without intermediate augmentation and adds `head_breakdown` (`box` channels `[:, :4, :]` vs. `class` channels `[:, 4:, :]`) for YOLO-shaped outputs.
- **Stage-2 marginal scoring:** `score_marginal_sensitivity()` performs leave-1-out exclusion trials (reusing `calibration.cache`) to rank candidates by actual end-to-end composite output drift improvement (`delta_composite`, `delta_mse`).

### 3.4 Policy & Head-Tail Protection (`qaas/quant/policy.py`)
- Defaults to `prefer_quant_producer=True` so fused activations (e.g., `Relu` fused into `Conv`) exclude the compute node (`conv_stem`) rather than breaking fusion with a dead/fused name (`relu_stem`).
- Guards unnamed nodes so synthetic labels (`Conv_0`) and colliding `op_type` strings are never passed to ORT's `nodes_to_exclude`.
- Supports metric-aware sorting (`ranking_metric`), `min_mse` filtering (prevents near-zero activations with `mse=0.0` from displacing high-MSE layers), `exclude_op_types` allowlisting, `extra_excluded_nodes`, and `detect_yolo_head_tail_nodes()` (walks backward from YOLO graph outputs through post-`Conv` decode ops to keep the decode tail in FP32).
- `detect_weight_bias_outliers()` inspects per-channel `Conv`/`Gemm` weight-range and bias/weight-scale ratios (automatically flagging `/model.10/m/m.0/attn/qkv/conv/Conv` on `YOLO11n` with ratio `5.97e10`).
- `build_semantic_candidate_groups()` groups coherent blocks (`outlier:*`, `block:cls_head_cv3_*`, `block:*/attn`, and SiLU triplets) so Stage-3 exclusions do not break internal QDQ alignment.

### 3.4b Constant-Memory Streaming Calibration (`qaas/quant/streaming_calib.py`)
- Two-pass online min/max + fixed-bin (`2048` / `4096`) numpy histogram calibrator computing percentile clipping bounds (`p99.9`, `p99.99`) in `O(num_bins)` RAM per tensor—avoiding ORT `Entropy` calibrator OOM on `<= 4 GiB` WSL2 VMs.
- Supports `unclipped_substrings` (e.g., `("cv3", "Softmax", "/attn/")`) so sparse positive YOLO classification logits and attention softmax peaks retain exact Pass-1 `MinMax` bounds while backbone/neck/box activations benefit from outlier clipping.
- Emits ORT-compatible `TensorsData` JSON `calibration.cache` including `"calibration_method"` and `"smooth_quant"` header keys.

### 3.5 Two-Stage QDQ Optimizer (`qaas/quant/optimizer.py`)

```mermaid
flowchart TD
    S1["Stage 1: Outer PTQ Recipe Sweep\n(A8W8, Sym A8W8, A16W8, Streaming p99.9,\nopt-in Entropy/Percentile)"] --> W["Select lowest (composite_score, output_mse)"]
    W --> S2["Stage 2: Cumulative Sensitivity\n(analyze_layer_sensitivity + outlier detection)"]
    S2 --> Pool["Build semantic block groups\n(cv3, attn, SiLU triplets, outliers)"]
    Pool --> Loop{"accepted < max_exclude and\ncomposite > target_composite?"}
    Loop -- "No" --> Out["Write model_best.onnx, policy_best.json,\nsweep_results.json, optimization_report.md (Pareto table)"]
    Loop -- "Yes" --> Marg["Score remaining blocks/nodes\n(reuse winning calibration.cache & act/wt types)"]
    Marg --> Trial["Evaluate trial excluding current + top candidate"]
    Trial --> Check{"improvement >= min_improvement?"}
    Check -- "Yes" --> Accept["Accept; reset patience; update model_best.onnx"] --> Loop
    Check -- "No" --> Revert["Revert; reject_count += 1; stop at patience"] --> Out
```

Default outer PTQ recipe groups (all WSL2 memory-safe, with `gc.collect()` between recipes):
- `DEFAULT_PTQ_RECIPES`: `a8w8_minmax_per_tensor`, `a8w8_minmax_per_tensor_head_fp32`, `a8w8_minmax_per_channel`, `a8w8_minmax_per_channel_head_fp32`, `a8w8_sym_minmax_per_channel_head_fp32` (`QInt8`/`QInt8`).
- `A16W8_PTQ_RECIPES` (`--include-a16w8`, default `True`): `a16w8_minmax_per_channel_head_fp32` (`QUInt16`/`QInt8`).
- `STREAMING_PERCENTILE_RECIPES` (`--include-streaming-percentile`, default `True`): `a8w8_p999_per_channel_head_fp32`, `a8w8_p9999_safe_per_channel_head_fp32` (`p99.99`, `4096` bins, unclipped `cv3`/`Softmax`/`/attn/`), and `a16w8_p999_per_channel_head_fp32` (filtered out automatically when `--no-include-a16w8` is passed).
- `HISTOGRAM_PTQ_RECIPES` (`--include-histogram-methods`, default `False`): `entropy_per_channel`, `percentile_per_channel` (high RAM; opt-in only).

> Note: For `QUInt16` QDQ nodes, ORT automatically upgrades opset `17 → 21`. Verify 16-bit activation/opset support per target NPU (`Hailo a16_w8`, `TI TIDL`, `Qualcomm QNN`, `TensorRT`).

Temporary per-recipe and trial `.onnx`/`.cache` files live in `out_dir/_opt_tmp` and are always removed in `finally`.

### 3.6 Reporting & COCO Evaluation (`qaas/report/schema.py`, `scripts/eval_coco_map.py`)
- `write_diff_report()` writes `report.json` (schema `0.2`) and `report.md` including latency stats, `NMSE`, `SQNR (dB)`, optional YOLO `[box]`/`[class]` head-breakdown rows, calibration provenance, diagnostics summary, and top sensitive tensors.
- `scripts/eval_coco_map.py` runs pure-NumPy decoding, class-aware greedy NMS, and COCO `mAP50` / `mAP50-95` scoring across one or more ONNX models (first = FP32 reference), strictly excluding calibration `image_id` entries listed in `--exclude-manifest`.

### 3.7 Benchmarking & Hailo IPC Bridge (`qaas/backends/`)
- `OrtRunner.benchmark()` implements `TargetBackend` with `ORT_SEQUENTIAL`, optional thread pinning (`intra_op_num_threads`), dtype-correct dummy inputs, `gc.collect()` prior to timing, and full distribution stats (`min`, `mean`, `std`, `p50`, `p95`, `p99`, `iqr`) plus runtime metadata.
- `compile_hef_via_hailo_venv()` resolves `HAILO_VENV_PYTHON` and `HAILO_WORKER_SCRIPT`, validates input/output existence, enforces `timeout_s=1800`, returns `status: "skipped"` when the Hailo venv/worker is absent, and parses structured JSON status output.

---

## 4. Module & Contract Reference

| Path | Lines | Role | Contract / Tests |
|---|---:|---|---|
| [qaas/cli.py](../qaas/cli.py) | 376 | Typer CLI: `analyze`, `run`, `optimize` | [test_hardening.py](../tests/test_hardening.py) |
| [qaas/analyzer/graph_info.py](../qaas/analyzer/graph_info.py) | 85 | ONNX validation, shapes, op counts, `RISKY_OPS` | [test_gaps_fixes.py](../tests/test_gaps_fixes.py) |
| [qaas/quant/calib.py](../qaas/quant/calib.py) | 150 | Calibration loader, `letterbox_rgb`, synthetic fallback | [test_hardening.py](../tests/test_hardening.py), [test_qdq_phases.py](../tests/test_qdq_phases.py) |
| [qaas/quant/streaming_calib.py](../qaas/quant/streaming_calib.py) | 226 | Constant-memory two-pass streaming percentile cache | [test_accuracy_upgrades.py](../tests/test_accuracy_upgrades.py) |
| [qaas/quant/sensitivity.py](../qaas/quant/sensitivity.py) | 1096 | Topology, fan-out parity, multi-hop QDQ, 3-tier matching, `nmse`/`sqnr_db`, head breakdown, marginal scorer | [sensitivity_contract.md](contracts/sensitivity_contract.md), [test_sensitivity_mapping.py](../tests/test_sensitivity_mapping.py), [test_qdq_phases.py](../tests/test_qdq_phases.py), [test_gaps_fixes.py](../tests/test_gaps_fixes.py) |
| [qaas/quant/policy.py](../qaas/quant/policy.py) | 324 | Fusion-safe policy, head-tail detection, bias/weight outlier detector, semantic block groups | [test_sensitivity_mapping.py](../tests/test_sensitivity_mapping.py), [test_qdq_phases.py](../tests/test_qdq_phases.py), [test_accuracy_upgrades.py](../tests/test_accuracy_upgrades.py) |
| [qaas/quant/optimizer.py](../qaas/quant/optimizer.py) | 583 | A8W8/A16W8/streaming PTQ sweep + block-level greedy loop with patience | [test_qdq_phases.py](../tests/test_qdq_phases.py), [test_accuracy_upgrades.py](../tests/test_accuracy_upgrades.py) |
| [qaas/report/schema.py](../qaas/report/schema.py) | 185 | Schema `0.2` `report.json` & `report.md` writer | [test_hardening.py](../tests/test_hardening.py) |
| [qaas/backends/base.py](../qaas/backends/base.py) | 40 | `TargetBackend` protocol & `BenchmarkResult` | [test_hardening.py](../tests/test_hardening.py) |
| [qaas/backends/ort_runner.py](../qaas/backends/ort_runner.py) | 112 | Thread-pinned CPU ORT latency benchmarking | [test_hardening.py](../tests/test_hardening.py) |
| [qaas/backends/hailo_adapter.py](../qaas/backends/hailo_adapter.py) | 173 | Env-configurable Hailo DFC subprocess bridge | [hailo_worker_contract.md](contracts/hailo_worker_contract.md), [test_hardening.py](../tests/test_hardening.py), [test_gaps_fixes.py](../tests/test_gaps_fixes.py) |
| [scripts/sample_calib.py](../scripts/sample_calib.py) | 195 | Stratified COCO/local calibration sampler + SHA-256 manifest | — |
| [scripts/eval_coco_map.py](../scripts/eval_coco_map.py) | 374 | Pure-NumPy held-out COCO `val2017` mAP evaluator | [test_qdq_phases.py](../tests/test_qdq_phases.py) |
| [scripts/hailo_compile_worker.py](../scripts/hailo_compile_worker.py) | 120 | Isolated Hailo DFC worker (contract v1.0, lazy SDK import) | [test_gaps_fixes.py](../tests/test_gaps_fixes.py) |

---

## 5. Known Limitations & Next Steps

### Verified Results (`500` held-out COCO `val2017` images, excluding `64` calib IDs)
- **`YOLOv8n` (`runs/yolov8n_v2/model_best.onnx`, `4.939 MB`):** `a16w8_minmax_per_channel_head_fp32` + `block:cls_head_cv3_all` (`Box 38.9 dB / Class 25.3 dB`, `composite 0.003524`) achieved **`mAP50=0.53215` (`Δ=-0.00014`, 99.97% retained)** and **`mAP50-95=0.38611` (`Δ=-0.00123`, 99.68% retained)** vs. FP32 (`0.53229 / 0.38734`).
- **`YOLO11n` (`runs/yolo11n_v2/model_best.onnx`, `3.257 MB`):** `a16w8_minmax_per_channel_head_fp32` + `block:/model.10/m/m.0/attn` (`Box 40.3 dB / Class 21.7 dB`, `composite 0.00681`) achieved **`mAP50=0.56995` (`Δ=-0.00278`, 99.51% retained)** and **`mAP50-95=0.41608` (`Δ=-0.00350`, 99.17% retained)** vs. FP32 (`0.57273 / 0.41958`).
- **Pure `A8W8` Clipping (`a8w8_minmax` vs `a8w8_p999` vs `a8w8_p9999_safe`):** Global `p99.9` hurt pure `A8W8` (`YOLOv8n`: `0.48835 → 0.46965 mAP50`, `YOLO11n`: `0.49439 → 0.47305 mAP50`) because `<0.05%` of `cv3.*.2` logits are positive, clamping them to `0.0` (and clipping `YOLO11n` `attn/Softmax` `0.864 → 0.116`). Using `a8w8_p9999_safe` (`p99.99`, `4096` bins, unclipped `cv3`/`Softmax`/`/attn/`) beat `a8w8_minmax` on both models with zero extra FP32 nodes: **`YOLOv8n` `0.49279 / 0.35336`** (`+0.00444 / +0.00723` vs `MinMax`) and **`YOLO11n` `0.50311 / 0.35781`** (`+0.00872 / +0.00887` vs `MinMax`).
- **Tests:** `.venv/bin/python -m pytest -v tests/` → **42 passed**.

### Prioritized Next Steps
- **P1 — Multi-hardware export variants:** Produce a `simplify=True` folded `yolov8n.onnx` and optional split-head (6-output) variants for Hailo DFC, TI TIDL, Qualcomm QNN, and NVIDIA TensorRT validation (confirming opset 21 / `QUInt16` compatibility per vendor; use `a8w8_p9999_safe` on pure-`A8W8` NPUs).
- **P1 — Full `val2017` evaluation:** Scale `scripts/eval_coco_map.py` across `1,000+` (or all `4,936` non-calibration) `val2017` images for final vendor-handoff numbers.
- **P2 — Real `hailo_venv` compile check:** Install Hailo DFC inside `~/hailo_ws/hailo_venv` and run [hailo_compile_worker.py](../scripts/hailo_compile_worker.py) against `models/yolov8n.onnx` and `models/yolo11n.onnx`.
- **P2 — Model comparison command:** Add a lightweight `qaas compare <run_a> <run_b>` helper to diff `report.json`, `sweep_results.json`, and `eval_map.json`.
