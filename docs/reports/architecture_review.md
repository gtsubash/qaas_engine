# `qaas_engine` Architectural & Code Review

- **Date:** 2026-12-25
- **Commit Reviewed:** `413fc51` + WSL2 memory-safe optimizer fix (`qaas/quant/optimizer.py`, `qaas/cli.py`); prior review baselines: `4c8c2b0`, `7426688`
- **Mode:** Post-Phase-1–3 architecture review & empirical COCO `mAP` audit
- **Living Design Doc:** [design.md](../design.md)
- **Contract / Skill References:**
  - [sensitivity_contract.md](../contracts/sensitivity_contract.md) (31 lines)
  - [hailo_worker_contract.md](../contracts/hailo_worker_contract.md) (49 lines)
  - [skill.md](../../.agents/skills/sensitivity-analyzer/skill.md) (26 lines)
- **Primary Files Reviewed:**
  - [sensitivity.py](../../qaas/quant/sensitivity.py) (859 lines)
  - [policy.py](../../qaas/quant/policy.py) (76 lines)
  - [calib.py](../../qaas/quant/calib.py) (111 lines)
  - [ort_runner.py](../../qaas/backends/ort_runner.py) (112 lines)
  - [base.py](../../qaas/backends/base.py) (40 lines)
  - [hailo_adapter.py](../../qaas/backends/hailo_adapter.py) (173 lines)
  - [schema.py](../../qaas/report/schema.py) (168 lines)
  - [cli.py](../../qaas/cli.py) (233 lines)
  - [graph_info.py](../../qaas/analyzer/graph_info.py) (80 lines)
  - [test_sensitivity_mapping.py](../../tests/test_sensitivity_mapping.py) (508 lines) & [test_hardening.py](../../tests/test_hardening.py) (165 lines)
  - Tooling: [pyproject.toml](../../pyproject.toml) (30 lines), [agy_sensitivity.sh](../../scripts/agy_sensitivity.sh) (29 lines)

---

## Executive Summary & Verification Snapshot

Following commit **`4c8c2b0`**, every P0 correctness bug, test-tooling mismatch, repository clutter item, CLI/calibration gap, `OrtRunner` protocol issue, and Hailo IPC contract gap from the `7426688` review has been resolved. The test suite now runs under `pytest` with **20/20 tests passing**, `runs/chain/model_mixed.onnx` no longer suffers the `Conv+Relu` fusion regression, and **`models/yolo11n.onnx` scores 331/331 tensors (0 unmapped, 0 skipped, 0 partial-batch issues)** in **37.76s** (~**1.81 GB** peak RSS).

The main remaining work has shifted from **pipeline correctness** to **closing the final `ΔmAP50-95` gap & DFC execution**: testing `model.10.m.0.attn.qkv.conv` exclusion / `A16W8` on `YOLO11n`, scaling `eval_coco_map.py` beyond 200 held-out images, generating `simplify=True` / split-head vendor exports, and implementing `scripts/hailo_compile_worker.py` in the isolated Hailo venv. (`calib_imgs/` now holds **64 real COCO `val2017` images**, `--letterbox` and ranking CLI controls are live, and the `YOLOv8n`/`YOLO11n` `MinMax` sweeps are complete.)

| Check | Result |
|---|---|
| Environment | Python `3.14.4`, `onnx==1.24.0`, `onnxruntime==1.32.0`, `pytest==9.2.0`, 8 CPUs, providers `['AzureExecutionProvider', 'CPUExecutionProvider']` |
| Compilation & Tests | `py_compile` clean on all 8 modules; `.venv/bin/python -m pytest -v tests/` → **20 passed in 1.54s** |
| Target Isolation | Zero Hailo/NPU/DFC imports or assumptions in `qaas/quant/sensitivity.py` |
| `runs/smoke` (`100` runs, `15` warmup) | `1/1` matched, `0` unmapped; FP32 `0.086 ms`, INT8 `0.103 ms`, Mixed `0.132 ms` |
| `runs/chain` (`100` runs, `15` warmup) | `2/2` matched, `1` fused unmapped (`c1`); `excluded_nodes: ["conv_head", "conv_stem"]` (clean 3-node FP32 graph); `output` drift **`0.000173` → `0.0`** |
| `runs/yolo11n` (`16` synthetic, `4` probe, `50` runs) | **331/331** matched & scored (`330 dq_trace`, `1 exact`), `0` unmapped/skipped/partial-batch; **37.76s** wall clock, **1.81 GB** peak RSS; FP32 `85.526 ms` (`10.244 MB`) → INT8 `54.258 ms` (`2.983 MB`) → Mixed `67.446 ms` (`3.174 MB`) |

### Resolved in `4c8c2b0`

| Prior Priority | Area | Resolution |
|---|---|---|
| **P0** | [policy.py](../../qaas/quant/policy.py#L10-L76) | `prefer_quant_producer=True` default excludes `conv_stem` instead of fused `relu_stem` (fixed 13-node regression → clean 3-node FP32 graph); optional `exclude_op_types`; fixed `top_k_exclude <= 0` |
| **P0** | [sensitivity.py](../../qaas/quant/sensitivity.py#L354-L370) | Single-pass `float64` `_pair_drift_metrics`: all-zero pairs yield `cosine_drift=0.0, mse=0.0`; `cos` clamped to `[-1.0, 1.0]`; `-0.0` normalized; sorts on unrounded floats before 6-decimal rounding |
| **P0** | [sensitivity.py](../../qaas/quant/sensitivity.py#L691-L764) | Partial-batch `non_finite` / `shape_mismatch` / `dtype_mismatch` surfaced in `diagnostics["partial_batch_issues"]` + `WARNING` + `partial_batch_issue_count` |
| **P0** | [sensitivity.py](../../qaas/quant/sensitivity.py) / [cli.py](../../qaas/cli.py) | Removed dead `_build_dq_to_producer_map`, unreachable branch in `_augment_model_with_outputs`, and unused `Optional` |
| **P0** | Tooling & Layout | Installed `pytest 9.2.0`, declared `[project.optional-dependencies] dev` in [pyproject.toml](../../pyproject.toml#L19-L21), deleted `qaas/reports/` and empty stray root dirs (`~p/`, `report/`, `backends/`) |
| **P1** | [cli.py](../../qaas/cli.py#L34-L200) | Reuses `info["inputs"]`, fixes dynamic batch dim (`0 -> 1`, spatial → `--imgsz`), saves full `sensitivity_rows.json`, reuses `calibration.cache`, exposes `--per-channel`, `--calibrate-method`, `--max-probe-batches`, `--warmup`, `--runs`, `--threads`, `--imgsz`, adds post-export `compute_output_drift` |
| **P1** | [calib.py](../../qaas/quant/calib.py#L14-L96) | Added `load_calib_batches_with_meta`, 4D/channel validation, corrupt-image `try/except`, explicit `WARNING` on synthetic fallback, consistent `max_samples`, metadata flags |
| **P1** | [schema.py](../../qaas/report/schema.py#L11-L168) | Bumped `schema_version` to `0.2`; adds `sensitivity_diagnostics_summary`, `output_drift_comparison`, `calibration`, `runtime`, `exclusion_strategy`, and `Top Sensitive Tensors` table |
| **P1** | [base.py](../../qaas/backends/base.py#L8-L38) / [ort_runner.py](../../qaas/backends/ort_runner.py#L14-L112) | Aligned `TargetBackend` & `OrtRunner` signatures, `ORT_SEQUENTIAL`, optional thread pinning, `gc.collect()`, `uint8 [0, 256)` & dtype guards, defaults `runs=100, warmup=15`, full stats (`min`/`mean`/`std`/`p50`/`p95`/`p99`/`iqr`) + env metadata |
| **P2** | [hailo_worker_contract.md](../contracts/hailo_worker_contract.md) / [hailo_adapter.py](../../qaas/backends/hailo_adapter.py#L10-L173) | Versioned IPC contract `1.0`, `HAILO_VENV_PYTHON` / `HAILO_WORKER_SCRIPT` env resolution, `onnx_path`/HEF checks, `timeout_s=1800`, JSON parsing |

---

## 1. What the Implementation Does (End-to-End Flow)

[cli.py](../../qaas/cli.py) exposes two Typer commands:

- **`qaas analyze <model>`** ([cli.py#L51-L54](../../qaas/cli.py#L51-L54)): calls [`analyze_onnx`](../../qaas/analyzer/graph_info.py#L21-L80), runs `onnx.checker.check_model` and `shape_inference.infer_shapes`, computes size/opsets/weight bytes/input shapes/dynamic flags/top 12 ops/`RISKY_OPS`, and prints JSON.
- **`qaas run <model> <calib_dir>`** ([cli.py#L58-L229](../../qaas/cli.py#L58-L229)): executes the full FP32 → INT8 PTQ → sensitivity → policy → mixed-precision → output drift check → benchmark → diff report pipeline.

```mermaid
flowchart LR
    A["FP32 ONNX model"] --> B["analyze_onnx\n(graph_info.py)"]
    B --> C["load_calib_batches_with_meta\n(calib.py)"]
    C --> D["quantize_static\n(INT8 QDQ + calibration.cache)"]
    D --> E["model_int8.onnx"]
    A --> F["analyze_layer_sensitivity\n(sensitivity.py, ORT_DISABLE_ALL)"]
    E --> F
    C --> F
    F --> G["sensitivity_rows.json +\nsensitivity_diagnostics.json"]
    F --> H["build_mixed_precision_policy\n(policy.py, quant_producer)"]
    H --> I["policy.json"]
    I --> J["quantize_static\n(nodes_to_exclude + reuse cache)"]
    C --> J
    J --> K["model_mixed.onnx"]
    E --> L["compute_output_drift\n(sensitivity.py)"]
    K --> L
    A --> M["OrtRunner.benchmark\n(ort_runner.py, 100 runs)"]
    E --> M
    K --> M
    B --> N["write_diff_report\n(schema.py v0.2)"]
    G --> N
    I --> N
    L --> N
    M --> N
    N --> O["report.json + report.md"]
    E -. "IPC contract v1.0" .-> P["hailo_adapter.py\n(worker pending)"]
```

### Artifacts Produced by `qaas run`

| Artifact | Producer | Notes |
|---|---|---|
| `calibration.cache` | `quantize_static` ([cli.py#L104-L150](../../qaas/cli.py#L104-L150)) | Shared across INT8 PTQ and Mixed QDQ exports (no double calibration) |
| `model_int8.onnx` | `quantize_static` ([cli.py#L109-L119](../../qaas/cli.py#L109-L119)) | `QuantFormat.QDQ`, `QUInt8` activations, `QInt8` weights, configurable `--per-channel` & `--calibrate-method` |
| `sensitivity_rows.json` | [`analyze_layer_sensitivity`](../../qaas/quant/sensitivity.py#L589-L773) | Full ranked list of all scored tensors with provenance keys |
| `sensitivity_diagnostics.json` | [`analyze_layer_sensitivity`](../../qaas/quant/sensitivity.py#L589-L773) | Topology summary, matched/unmapped/skipped/`partial_batch_issues`, ignored groups |
| `policy.json` | [`build_mixed_precision_policy`](../../qaas/quant/policy.py#L10-L76) | `exclusion_strategy`, `excluded_nodes`, `top_sensitive_tensors` |
| `model_mixed.onnx` | `quantize_static` ([cli.py#L138-L150](../../qaas/cli.py#L138-L150)) | Re-quantized with `nodes_to_exclude=policy["excluded_nodes"]` |
| `report.json`, `report.md` | [`write_diff_report`](../../qaas/report/schema.py#L11-L168) | Schema `0.2`: graph, benchmarks, policy, diagnostics summary, output drift comparison, calibration & runtime metadata |

---

## 2. How It Does It (Algorithms & Design)

### 2.1 Graph Augmentation & ORT Execution

- [`_collect_known_types`](../../qaas/quant/sensitivity.py#L40-L63) gathers element types from initializers, `input`/`value_info`/`output`, `Constant` node values, and `DequantizeLinear` output dtypes inferred from `scale`.
- [`_augment_model_with_outputs`](../../qaas/quant/sensitivity.py#L300-L338) clones each model, runs `shape_inference.infer_shapes` (with fallback on exception), and appends every numeric intermediate tensor while keeping existing graph outputs (FP32 skips `{"Constant"}`; quant skips `{"Constant", "QuantizeLinear"}`).
- Augmented models live in `work_dir/_sensitivity_tmp` ([sensitivity.py#L625-L627](../../qaas/quant/sensitivity.py#L625-L627)), always deleted in `finally`.
- Sessions run on `CPUExecutionProvider` with `ORT_DISABLE_ALL`; feed dicts are filtered to declared session input names ([sensitivity.py#L682-L683](../../qaas/quant/sensitivity.py#L682-L683), [line 810](../../qaas/quant/sensitivity.py#L810)).

### 2.2 Producer/Consumer Mapping, QDQ Tracing & 3-Tier Matching

- [`_build_tensor_topology`](../../qaas/quant/sensitivity.py#L66-L229) maps tensors to canonical node labels (`node.name or f"{node.op_type}_{idx}"`), traces transparently through QDQ when `transparent_qdq=True`, excludes initializers/`Constant` outputs from data edges, and classifies `is_linear_chain`.
- [`_analyze_quant_qdq`](../../qaas/quant/sensitivity.py#L243-L297) traces `DequantizeLinear` outputs one hop back through `QuantizeLinear` ([line 277](../../qaas/quant/sensitivity.py#L277)) and classifies each DQ output as `weight_dq`, `graph_input_dq`, `graph_output_dq`, or `activation_dq`.
- [`_match_tensors`](../../qaas/quant/sensitivity.py#L414-L586) executes the 3-tier cascade:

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
    U --> M["Single-pass float64 drift & MSE\n(zero-norm guard, partial-batch tracking)"]
    M --> R["Sort unrounded (drift, mse) desc;\nround to 6 decimals"]
```

- [`_is_fused_or_missing`](../../qaas/quant/sensitivity.py#L373-L397) detects fused FP32 intermediates (e.g., `c1` in `chain_conv.onnx`) via BFS across absent FP32 consumers.
- [`compute_output_drift`](../../qaas/quant/sensitivity.py#L776-L840) runs only shared graph outputs (no intermediate augmentation) to compare `model_int8.onnx` vs `model_mixed.onnx` against FP32.

### 2.3 Policy Generation, Benchmarking & Hailo IPC

- [`build_mixed_precision_policy`](../../qaas/quant/policy.py#L10-L76) resolves `quant_producer_node` first when `prefer_quant_producer=True` and present in `real_node_names` ([line 42](../../qaas/quant/policy.py#L42)), applies optional `exclude_op_types` filtering ([line 67](../../qaas/quant/policy.py#L67)), and guards `top_k_exclude > 0` ([line 38](../../qaas/quant/policy.py#L38)).
- [`OrtRunner.benchmark`](../../qaas/backends/ort_runner.py#L37-L112) validates file existence, configures `ORT_SEQUENTIAL` and optional thread pinning ([line 57](../../qaas/backends/ort_runner.py#L57)), generates dtype-correct dummy inputs (`_make_dummy_input`, [line 14](../../qaas/backends/ort_runner.py#L14)), runs `gc.collect()` before timing ([line 84](../../qaas/backends/ort_runner.py#L84)), and emits `min`/`mean`/`std`/`p50`/`p95`/`p99`/`iqr` + environment metadata ([line 92](../../qaas/backends/ort_runner.py#L92)).
- [`compile_hef_via_hailo_venv`](../../qaas/backends/hailo_adapter.py#L52-L173) implements `CONTRACT_VERSION = "1.0"` with env-var path resolution ([lines 14–30](../../qaas/backends/hailo_adapter.py#L14-L30)), structured JSON parsing ([line 32](../../qaas/backends/hailo_adapter.py#L32)), and `timeout=timeout_s` ([line 118](../../qaas/backends/hailo_adapter.py#L118)).

---

## 3. Remaining Open Improvement Points

### 3.1 Quantization Quality & Mixed-Precision Policy (Status After `413fc51` / `91a372f`)

All four gaps spotted in the earlier `4c8c2b0` synthetic baseline have since been resolved:

1. **Real calibration set populated (`565b49a` — Resolved):**
   - `calib_imgs/` (gitignored) now contains **64 stratified real COCO `val2017` images** matching `runs/calib/calib_manifest.json` (`74/80` categories, 0 empty buckets, min dHash Hamming `13`, `64/64` verified SHA-256).
   - *(Historical note: the original `runs/yolo11n` snapshot used 16 uniform random frames, which distorted `/model.23/Sigmoid_output_0` to `cosine_drift = 0.817916` with `mse = 0.0`.)*
2. **Metric-aware ranking & CLI controls (`413fc51` — Resolved):**
   - [cli.py](../../qaas/cli.py) and [policy.py](../../qaas/quant/policy.py) now expose `--ranking-metric` (`cosine` | `mse` | `nmse` | `sqnr`), `--min-mse`, `--exclude-op-types`, `--prefer-fp32-producer`, and `--exclude-head-tail`.
3. **YOLO letterbox preprocessing (`413fc51` — Resolved):**
   - [calib.py](../../qaas/quant/calib.py) implements `letterbox_rgb()` (`--letterbox`, pad value `114`, `"preprocessing": "letterbox_rgb_0_1"`).
4. **PTQ tuning sweep on real images (`91a372f` — Resolved):**
   - `qaas optimize` ran the 4 memory-safe `MinMax` recipes (`per-tensor`/`per-channel` × `head-FP32`) on both `YOLOv8n` (`runs/yolov8n_opt`) and `YOLO11n` (`runs/yolo11n_opt`), recovering `mAP50` from `0.000` to `0.52361` / `0.53316`.
   - `Entropy`/`Percentile` remain opt-in via `--include-histogram-methods` because ORT's `Entropy` calibrator OOM-killed a 3.8 GiB WSL2 VM on 64 × `640×640` images.

### 3.2 Performance, Topology Accounting & Minor Code Gaps (All Resolved)

- **Peak RAM & repeated model loads — Resolved:** Added optional `model` / `fp32_model` / `quant_model` reuse across [graph_info.py](../../qaas/analyzer/graph_info.py), [policy.py](../../qaas/quant/policy.py), [sensitivity.py](../../qaas/quant/sensitivity.py), [optimizer.py](../../qaas/quant/optimizer.py), and [cli.py](../../qaas/cli.py) (single `onnx.load` per command). Added optional `output_chunk_size` (`--output-chunk-size`): on `yolo11n.onnx` (`2` probe batches, `331/331` exact match), `output_chunk_size=0` ran in **`4.64s` / `1.10 GB` RSS** vs. `64` in `11.34s` / `1.17 GB` RSS (ORT's arena retains intermediate allocations across chunk evaluations, so `0` remains the optimal default).
- **`quant_stripped.fan_out_gt1_tensors` parity — Resolved:** Origin-deduplicated consumer counting in `_build_tensor_topology()` now yields **`fp32=115 == quant_stripped=115`** on `yolo11n.onnx` (fixed from `345`).
- **5 `sensitivity.py` subtleties — Resolved:** Implemented multi-hop cycle-guarded QDQ tracing (`_trace_qdq_origin`), `BRANCH_OPS` constant-bias `Add`/`Sub` check (`data_in_count > 1`), deterministic `duplicate_target` tie-breaking (`graph_output_dq` first, then lexicographical), `fused_or_missing` before `branched_positional_blocked`, and race-safe `work_dir/_sensitivity_tmp/<uuid>` cleanup.
- **WSL2 benchmark tail jitter — Resolved:** `qaas run --threads` now defaults to `min(4, os.cpu_count() or 1)` (matching `qaas optimize` and `eval_coco_map.py`; `--threads 0` still selects ORT auto). On `runs/yolo11n_real`, `--threads 4` cut FP32 `std` from `47.322 ms` to `12.245 ms` (**3.86×**) and `p99` from `290.251 ms` to `105.291 ms` (**2.76×**).
- **Hailo worker script — Implemented:** Created [hailo_compile_worker.py](../../scripts/hailo_compile_worker.py) honoring [hailo_worker_contract.md](../contracts/hailo_worker_contract.md) (`1.0`) with lazy `hailo_sdk_client` import; IPC round-trip verified in `test_hailo_worker_ipc_roundtrip`. (`~/hailo_ws/hailo_venv` is not yet populated on this WSL2 host.)
- **Minor layout note:** `models/.export_venv/` remains inside `models/` (properly gitignored via `.export_venv/` in [`.gitignore`](../../.gitignore)) to avoid breaking console-script shebangs.

---

## Post-`413fc51` Update: Phases 1–3 Implemented & Validated

Following `4c8c2b0`, commit `413fc51` implemented all three phases from the QDQ optimization roadmap (plus the WSL2 memory-safe `MinMax`-default fix on top of `413fc51`):

- **Phase 1 — Calibration & Ground-Truth Accuracy:** Added `letterbox_rgb()` (`--letterbox`) in [calib.py](../../qaas/quant/calib.py) and pure-NumPy held-out COCO `val2017` evaluator [eval_coco_map.py](../../scripts/eval_coco_map.py) (strictly excluding `runs/calib/calib_manifest.json` `image_id`s).
- **Phase 2 — Upgraded Sensitivity & Policy:** Added single-pass `nmse` / `sqnr_db`, YOLO `box` vs. `class` `head_breakdown` in `compute_output_drift()`, Stage-2 leave-1-out `score_marginal_sensitivity()` in [sensitivity.py](../../qaas/quant/sensitivity.py), generic `detect_yolo_head_tail_nodes()` + `ranking_metric` / `min_mse` / `extra_excluded_nodes` in [policy.py](../../qaas/quant/policy.py), and updated [schema.py](../../qaas/report/schema.py) & [sensitivity_contract.md](../contracts/sensitivity_contract.md).
- **Phase 3 — Two-Stage Optimizer & WSL2 OOM Fix:** Added [optimizer.py](../../qaas/quant/optimizer.py) and `qaas optimize` in [cli.py](../../qaas/cli.py). During initial validation on a **3.8 GiB WSL2 VM**, ORT's `Entropy` calibrator OOM-killed (`exit 137`) on 64 × `640×640` images; default `DEFAULT_PTQ_RECIPES` now runs 4 memory-safe `MinMax` recipes with `gc.collect()`, gating `Entropy`/`Percentile` behind `--include-histogram-methods`.
- **Tests:** `.venv/bin/python -m pytest -v tests/` → **40 passed in 5.79s**.

---

## Post-`35a6d72` Update: Tier 1 + Tier 2 Accuracy Upgrades

Analyzing `runs/yolov8n_opt` and `runs/yolo11n_opt` revealed that the **`class` head SQNR (`13.2–13.9 dB`) was ~15 dB worse than `box` (`27.8–28.8 dB`)**, and isolated single-node exclusions broke adjacent QDQ scale alignment. Implementing Tier 1 + Tier 2 resolved this:

- **Tier 1:** Added `a8w8_sym` (`QInt8`/`QInt8`), `a16w8` (`QUInt16`/`QInt8`), `detect_weight_bias_outliers()` (caught `YOLO11n` `/model.10/m/m.0/attn/qkv/conv/Conv` at ratio `5.97e10`), `build_semantic_candidate_groups()` (`outlier:*`, `cls_head_cv3_*`, `*/attn`, SiLU triplets), `patience=3`, and Pareto table output in [policy.py](../../qaas/quant/policy.py), [optimizer.py](../../qaas/quant/optimizer.py), and [cli.py](../../qaas/cli.py).
- **Tier 2:** Added constant-memory two-pass histogram calibrator [streaming_calib.py](../../qaas/quant/streaming_calib.py) (fixed missing ORT `calibration_method`/`smooth_quant` cache header keys after initial sweep; verified end-to-end with `quantize_static`).

### Verified 500-Image Held-Out COCO `val2017` `mAP` (`v1` vs `v2`)

| Model | Variant | `mAP50` | `mAP50-95` | `ΔmAP50 / ΔmAP50-95` | Size (MB) | Box / Class SQNR |
|---|---|---:|---:|---:|---:|---|
| **`YOLOv8n`** | FP32 (`models/yolov8n.onnx`) | `0.53229` | `0.38734` | — | `12.230` | — |
| **`YOLOv8n`** | `v1` (`a8w8` + head FP32) | `0.48387` | `0.34502` | `-0.04842 / -0.04232` | `3.497` | `28.8 / 13.2 dB` |
| **`YOLOv8n`** | **`v2`** (`a16w8` + `cv3` FP32) | **`0.53215`** | **`0.38611`** | **`-0.00014 / -0.00123`** | **`4.939`** | **`38.9 / 25.3 dB`** |
| **`YOLO11n`** | FP32 (`models/yolo11n.onnx`) | `0.57273` | `0.41958` | — | `10.244` | — |
| **`YOLO11n`** | `v1` (`a8w8` + head FP32) | `0.49439` | `0.34894` | `-0.07834 / -0.07064` | `3.151` | `27.8 / 13.9 dB` |
| **`YOLO11n`** | **`v2`** (`a16w8` + `attn` FP32) | **`0.56995`** | **`0.41608`** | **`-0.00278 / -0.00350`** | **`3.257`** | **`40.3 / 21.7 dB`** |

- *Portability note:* ORT auto-upgrades opset `17 → 21` for `QUInt16` QDQ nodes—verify 16-bit activation/opset support per target NPU.
- *Pure `A8W8` clipping finding (`500` held-out COCO `val2017` images):* Global `a8w8_p999` degraded `mAP50` vs `a8w8_minmax` (`YOLOv8n`: `0.48835 → 0.46965`, `YOLO11n`: `0.49439 → 0.47305`) by clamping sparse positive `cv3.*.2` logits to `0.0` and clipping `YOLO11n` `attn/Softmax` (`0.864 → 0.116`). Switching to `a8w8_p9999_safe` (`p99.99`, `4096` bins, unclipped `cv3`/`Softmax`/`/attn/`) improved pure `A8W8` over `MinMax` with zero extra FP32 layers: **`YOLOv8n` `0.49279 / 0.35336`** (`+0.00444 / +0.00723`) and **`YOLO11n` `0.50311 / 0.35781`** (`+0.00872 / +0.00887`).

---

## 4. Prioritized Next Steps

| Priority | Action | Concrete Target |
|---|---|---|
| **P1** | Multi-hardware export variants | Produce `simplify=True` folded `yolov8n.onnx` and optional split-head (6-output) variants for Hailo DFC, TI TIDL, Qualcomm QNN, and NVIDIA TensorRT (using `a8w8_p9999_safe` on pure-`A8W8` NPUs) |
| **P1** | Scale held-out COCO `val2017` evaluation | Run `scripts/eval_coco_map.py` across `1,000+` (or all `4,936` non-calibration) `val2017` images for tight vendor baselines |
| **P2** | Populate `hailo_venv` & run worker end-to-end | Install Hailo DFC inside `~/hailo_ws/hailo_venv` and run [hailo_compile_worker.py](../../scripts/hailo_compile_worker.py) against `models/yolov8n.onnx` and `models/yolo11n.onnx` |
| **P2** | Run comparison helper | Add `qaas compare <run_a> <run_b>` to diff `report.json`, `sweep_results.json`, and `eval_map.json` artifacts |

---

## Appendix A: `runs/chain` Before vs After (`7426688` → `4c8c2b0`)

| Aspect | `7426688` (Before) | `4c8c2b0` (After) |
|---|---|---|
| `policy.exclusion_strategy` | implicit (`producer_node`) | `quant_producer` |
| `excluded_nodes` | `["relu_stem"]` | `["conv_head", "conv_stem"]` |
| `model_mixed.onnx` node count | **13** (broke `Conv+Relu` fusion; added `c1` Q/DQ) | **3** (clean FP32 graph) |
| `model_mixed.onnx` size | 0.005 MB (larger than 0.004 MB INT8) | 0.011 MB (full FP32) |
| `output` drift (INT8 → Mixed) | unmeasured | `0.000173` → **`0.0`** (`MSE 9.2e-05` → **`0.0`**) |

## Appendix B: Verified Baseline Runs (`4c8c2b0`, Synthetic Calibration)

| Run | Calib Samples | Runs / Warmup | FP32 p50 / p99 (ms) | INT8 p50 / p99 (ms) | Mixed p50 / p99 (ms) | Sizes FP32 / INT8 / Mixed (MB) | Matched / Scored | Output Drift (INT8 → Mixed) |
|---|---:|---:|---:|---:|---:|---|---:|---|
| `runs/smoke` | 32 | 100 / 15 | 0.086 / 0.343 | 0.103 / 0.443 | 0.132 / 0.178 | 0.002 / 0.001 / 0.001 | 1 / 1 | `1e-06` → `1e-06` |
| `runs/chain` | 32 | 100 / 15 | 0.308 / 4.358 | 0.199 / 0.281 | 0.181 / 0.295 | 0.011 / 0.004 / 0.011 | 2 / 2 | `0.000173` → `0.0` |
| `runs/yolo11n` | 16 | 50 / 10 | 85.526 / 290.251 | 54.258 / 79.452 | 67.446 / 96.433 | 10.244 / 2.983 / 3.174 | **331 / 331** | `0.001161` → `0.001187` |

- **`runs/yolo11n` diagnostics:** `330 dq_trace` + `1 exact` (`output0`); `0` unmapped FP32, `0` unmapped quant, `0` skipped, `0` partial-batch issues; `ignored_tensors`: `weight_dq=178`, `graph_input_dq=1`, `q_output=332`, `pre_q_matched=331`, `augmentation_skipped=0`; wall clock **37.76s**, peak RSS **1,901,124 KB (~1.81 GB)**, `443%` CPU.
- **`runs/yolo11n` top-5 sensitive tensors (synthetic noise):**
  1. `/model.23/Sigmoid_output_0` — `drift=0.817916`, `mse=0.0`
  2. `/model.22/Split_output_0` — `drift=0.236655`, `mse=0.038579`
  3. `/model.10/m/m.0/ffn/ffn.1/conv/Conv_output_0` — `drift=0.229441`, `mse=0.204909`
  4. `/model.22/cv1/act/Mul_output_0` — `drift=0.154954`, `mse=0.028399`
  5. `/model.10/m/m.0/attn/proj/conv/Conv_output_0` — `drift=0.146673`, `mse=0.102673`

## Appendix C: Contract Compliance Matrices

### `sensitivity_contract.md`

| Contract Requirement | Status | Notes |
|---|---|---|
| Entry points (`score_layer_sensitivity`, `analyze_layer_sensitivity`, `compute_output_drift`) | Compliant | Backwards-compatible wrappers with `max_probe_batches: int = 8` |
| Sorted by unrounded `(cosine_drift, mse)` desc | Compliant | Verified by `test_unrounded_sort_preserves_sub_1e6_order` |
| Required & optional provenance keys | Compliant | All 9 keys populated |
| Diagnostics schema incl. `partial_batch_issues` & integer topology counts | Compliant | Verified on `yolo11n` (`331/331`) and partial-batch NaN test |
| Clean up `work_dir/_sensitivity_tmp` in `finally` | Compliant | Verified by `test_temp_dir_cleanup_on_exception` |
| Include existing `graph.output` tensors | Compliant | Verified by `test_smoke_conv_scores_graph_output` |
| Block positional fallback on non-linear graphs | Compliant | Verified by `test_branched_graph_blocks_positional_fallback` |
| Filter feeds to session input names | Compliant | Verified by `test_feed_filtering` |
| Numeric dtype, equal shape, finite single-pass `float64` + zero-norm guard | Compliant | Verified by `test_all_zero_tensors_have_zero_drift` and `test_dtype_shape_non_finite_guards` |
| No backend/NPU/DFC assumptions in CPU analyzer | Compliant | `grep -i "hailo\|npu\|dfc"` clean |

### `hailo_worker_contract.md` (`1.0`)

| Contract Requirement | Status | Notes |
|---|---|---|
| Env-var / default worker resolution (no hardcoded `/home/user/...`) | Compliant | `HAILO_VENV_PYTHON`, `HAILO_WORKER_SCRIPT`, home/repo defaults |
| Missing `onnx_path` → `status: "error", error_stage: "io"` | Compliant | Verified by `test_hailo_adapter_contract_paths` |
| Missing venv/worker → `status: "skipped"` | Compliant | Verified by `test_hailo_adapter_contract_paths` |
| Subprocess timeout → `status: "error", error_stage: "timeout"` | Compliant | Default `timeout_s=1800`; verified by unit test |
| Exit `0` with missing HEF → `status: "error", error_stage: "io"` | Compliant | Verified by unit test |
| Worker JSON parsing (`--json-out` or trailing stdout line) | Compliant | Implemented in `_parse_worker_json` |
| Actual `scripts/hailo_compile_worker.py` implementation | Compliant (IPC) | Lazy `hailo_sdk_client` import; verified round-trip via `test_hailo_worker_ipc_roundtrip` (`hailo_venv` pending install) |
