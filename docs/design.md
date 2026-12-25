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

### 3.5 Two-Stage QDQ Optimizer (`qaas/quant/optimizer.py`)

```mermaid
flowchart TD
    S1["Stage 1: Outer PTQ Recipe Sweep\n(4 MinMax recipes + opt-in Entropy/Percentile\nwith per-recipe calibration.cache)"] --> W["Select lowest (composite_score, output_mse)"]
    W --> S2["Stage 2: Cumulative Sensitivity\n(analyze_layer_sensitivity on winning PTQ)"]
    S2 --> Pool["Build compact candidate_pool\n(build_mixed_precision_policy, exclude_head_tail respected)"]
    Pool --> Loop{"max_exclude > 0 and\ncomposite > target_composite?"}
    Loop -- "No" --> Out["Write model_best.onnx, policy_best.json,\nsweep_results.json, optimization_report.md"]
    Loop -- "Yes" --> Marg["score_marginal_sensitivity\n(leave-1-out using winning calibration.cache)"]
    Marg --> Trial["Quantize trial excluding current + top node"]
    Trial --> Check{"improvement >= min_improvement?"}
    Check -- "Yes" --> Accept["Accept node; update model_best.onnx"] --> Loop
    Check -- "No" --> Revert["Revert & stop (no_further_improvement)"] --> Out
```

Default outer PTQ recipes (`DEFAULT_PTQ_RECIPES`, memory-safe on `<= 4 GiB` WSL2 VMs, with `gc.collect()` between recipes):
1. `minmax_per_tensor` (`MinMax`, per-tensor)
2. `minmax_per_tensor_head_fp32` (`MinMax`, per-tensor, detected YOLO head-tail excluded)
3. `minmax_per_channel` (`MinMax`, per-channel)
4. `minmax_per_channel_head_fp32` (`MinMax`, per-channel, detected YOLO head-tail excluded)

Opt-in histogram recipes (`HISTOGRAM_PTQ_RECIPES`, enabled via `--include-histogram-methods`):
5. `entropy_per_channel` (`Entropy`, per-channel)
6. `percentile_per_channel` (`Percentile`, per-channel)

> Note: ORT's `Entropy` calibrator OOM-killed (`exit 137`) a 3.8 GiB WSL2 VM during 64 × `640×640` calibration, which is why histogram methods are opt-in rather than enabled by default.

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
| [qaas/cli.py](../qaas/cli.py) | 332 | Typer CLI: `analyze`, `run`, `optimize` | [test_hardening.py](../tests/test_hardening.py) |
| [qaas/analyzer/graph_info.py](../qaas/analyzer/graph_info.py) | 80 | ONNX validation, shapes, op counts, `RISKY_OPS` | — |
| [qaas/quant/calib.py](../qaas/quant/calib.py) | 150 | Calibration loader, `letterbox_rgb`, synthetic fallback | [test_hardening.py](../tests/test_hardening.py), [test_qdq_phases.py](../tests/test_qdq_phases.py) |
| [qaas/quant/sensitivity.py](../qaas/quant/sensitivity.py) | 1027 | Topology, 3-tier matching, `nmse`/`sqnr_db`, head breakdown, marginal scorer | [sensitivity_contract.md](contracts/sensitivity_contract.md), [test_sensitivity_mapping.py](../tests/test_sensitivity_mapping.py), [test_qdq_phases.py](../tests/test_qdq_phases.py) |
| [qaas/quant/policy.py](../qaas/quant/policy.py) | 157 | Fusion-safe exclusion policy, `detect_yolo_head_tail_nodes`, metric filtering | [test_sensitivity_mapping.py](../tests/test_sensitivity_mapping.py), [test_qdq_phases.py](../tests/test_qdq_phases.py) |
| [qaas/quant/optimizer.py](../qaas/quant/optimizer.py) | 346 | Memory-safe PTQ sweep + greedy marginal loop | [test_qdq_phases.py](../tests/test_qdq_phases.py) |
| [qaas/report/schema.py](../qaas/report/schema.py) | 185 | Schema `0.2` `report.json` & `report.md` writer | [test_hardening.py](../tests/test_hardening.py) |
| [qaas/backends/base.py](../qaas/backends/base.py) | 40 | `TargetBackend` protocol & `BenchmarkResult` | [test_hardening.py](../tests/test_hardening.py) |
| [qaas/backends/ort_runner.py](../qaas/backends/ort_runner.py) | 112 | Thread-pinned CPU ORT latency benchmarking | [test_hardening.py](../tests/test_hardening.py) |
| [qaas/backends/hailo_adapter.py](../qaas/backends/hailo_adapter.py) | 173 | Env-configurable Hailo DFC subprocess bridge | [hailo_worker_contract.md](contracts/hailo_worker_contract.md), [test_hardening.py](../tests/test_hardening.py) |
| [scripts/sample_calib.py](../scripts/sample_calib.py) | 195 | Stratified COCO/local calibration sampler + SHA-256 manifest | — |
| [scripts/eval_coco_map.py](../scripts/eval_coco_map.py) | 374 | Pure-NumPy held-out COCO `val2017` mAP evaluator | [test_qdq_phases.py](../tests/test_qdq_phases.py) |

---

## 5. Known Limitations & Next Steps

### Verified Results (`200` held-out COCO `val2017` images, excluding `64` calib IDs)
- **`YOLOv8n` (`runs/yolov8n_opt/model_best.onnx`, `3.497 MB`):** `minmax_per_channel_head_fp32` + greedy step 1 `/model.8/Split` (`composite 0.5024 → 0.0438`) recovered **`mAP50=0.52361` / `mAP50-95=0.37634`** from collapsed INT8 (`0.00000 / 0.00000`; FP32: `0.58478 / 0.42652`).
- **`YOLO11n` (`runs/yolo11n_opt/model_best.onnx`, `3.151 MB`):** `minmax_per_channel_head_fp32` (`composite 0.5049 → 0.0339`, `p50=57.499 ms` vs. `81.983 ms` FP32) recovered **`mAP50=0.53316` / `mAP50-95=0.37702`** from collapsed INT8 (`0.00000 / 0.00000`; FP32: `0.60693 / 0.44926`).
- **Key ORT diagnostic:** On `YOLO11n`, per-channel weight quantization warned `Increased scale[152] for weight model.10.m.0.attn.qkv.conv.weight by ratio 733.79` to accommodate bias scaling—a prime candidate for closing the remaining `-0.072` `mAP50-95` gap.

### Prioritized Next Steps
- **P0 — Close remaining `ΔmAP50-95` gap (`-0.050` / `-0.072`):** Test excluding `/model.10/m/m.0/attn/qkv/conv/Conv` on `YOLO11n`, evaluate `QUInt16` activations (`A16W8`) or bias-aware exclusions, and run `--include-histogram-methods` (`Entropy`/`Percentile`) on a larger-RAM host.
- **P0 — Larger held-out COCO `val2017` evaluation:** Re-run `scripts/eval_coco_map.py` across `1,000+` (or all `4,936` non-calibration) `val2017` images for statistically tighter vendor comparison baselines.
- **P1 — Multi-hardware export variants:** Produce a `simplify=True` folded `yolov8n.onnx` and optional split-head (6-output) variants for Hailo DFC, TI TIDL, Qualcomm QNN, and NVIDIA TensorRT validation.
- **P1 — Chunked sensitivity & fan-out accounting:** Chunk intermediate output fetches in `analyze_layer_sensitivity()` to lower peak RSS for models larger than `yolo11n.onnx`, and deduplicate `pre_q` / `dq_out` pairs in `quant_stripped.fan_out_gt1_tensors`.
- **P2 — Hailo compile worker:** Implement `scripts/hailo_compile_worker.py` inside the isolated `hailo_venv` conforming to [hailo_worker_contract.md](contracts/hailo_worker_contract.md) (`1.0`).
- **P2 — Model comparison command:** Add a lightweight `qaas compare <run_a> <run_b>` helper to diff `report.json`, `sweep_results.json`, and `eval_map.json` artifacts.
