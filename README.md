# qaas_engine

Hardware-agnostic **Quantization-as-a-Service (QaaS)** engine for ONNX graph inspection, CPU ONNX Runtime QDQ sensitivity profiling, fusion-safe mixed-precision policy generation, two-stage PTQ + marginal QDQ optimization, COCO mAP evaluation, latency benchmarking, and diff reporting—with an isolated subprocess IPC boundary for downstream Hailo DFC compilation.

## Key Features

- **ONNX Graph Analysis (`qaas analyze`):** Inspects IR version, opsets, initializer weight size, input shapes/dynamic axes, top ops, and risky ops (`Einsum`, `GridSample`, `NonMaxSuppression`, `Loop`, `If`, `ScatterND`, `Resize`).
- **Topology-Safe QDQ Sensitivity Profiling:** Scores intermediate activations in single-pass `float64` (`cosine_drift`, `mse`, `nmse`, `sqnr_db`) on CPU ONNX Runtime (`ORT_DISABLE_ALL`), tracing transparently across `QuantizeLinear`/`DequantizeLinear` with 3-tier matching (`exact` → `dq_trace` → `linear_positional`, blocked on non-linear graphs like `yolo11n.onnx`) and YOLO `head_breakdown` (`box` vs `class` channels).
- **Fusion-Safe Mixed-Precision Policy:** Defaults to `quant_producer` resolution so fused activations (e.g., `Relu` fused into `Conv`) exclude the compute op instead of breaking fusion, with metric-aware sorting (`--ranking-metric`), `--min-mse`, `--exclude-op-types`, `--prefer-fp32-producer`, and `--exclude-head-tail` (keeps detected post-`Conv` YOLO decode tail nodes in FP32).
- **Two-Stage QDQ Optimizer (`qaas optimize`):** Sweeps memory-safe `A8W8` (`QUInt8` & symmetric `QInt8`), `A16W8` (`QUInt16`/`QInt8`), and constant-memory streaming percentile clipping recipes (`streaming_calib.py`, including `a8w8_p9999_safe` which preserves unclipped `MinMax` bounds on sparse `cv3`/`Softmax`/`/attn/` tails; opt-in `--include-histogram-methods` for `Entropy`/`Percentile`), detects weight/bias scale outliers automatically, and runs a block-level greedy loop (`cv3` class head, `attn` blocks, SiLU triplets) with `patience=3` and revert-on-regression.
- **Deterministic Calibration & Letterbox Preprocessing:** Builds stratified `(brightness, density)` × COCO category calibration sets with 64-bit dHash deduplication, post-copy `PIL.Image.verify()`, and SHA-256 manifests (`scripts/sample_calib.py`), with optional aspect-preserving `--letterbox` preprocessing (`qaas/quant/calib.py`).
- **Pure-NumPy COCO Evaluation:** Evaluates held-out COCO `val2017` `mAP50` / `mAP50-95` across multiple ONNX variants (`scripts/eval_coco_map.py`) while strictly excluding calibration `image_id` entries from `--exclude-manifest`.
- **Thread-Pinned WSL2 Benchmarking & Diff Reports:** Reports `min`/`mean`/`std`/`p50`/`p95`/`p99`/`iqr`, artifact sizes, calibration provenance, diagnostics summary, and end-to-end output drift (`cosine_drift`, `mse`, `nmse`, `sqnr_db`, `[box]`/`[class]`).
- **Isolated Hailo DFC Bridge:** Keeps `qaas/quant/`, `qaas/report/`, and `qaas/cli.py` free of Hailo/NPU dependencies; compiler invocations go through `qaas/backends/hailo_adapter.py` under a versioned IPC contract.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["FP32 ONNX Model"] --> B["analyze_onnx\n(graph_info.py)"]
    B --> C["load_calib_batches_with_meta\n(calib.py, stretch or letterbox)"]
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
    E --> L["compute_output_drift\n(nmse, sqnr_db, head_breakdown)"]
    K --> L
    A --> M["OrtRunner.benchmark\n(ort_runner.py)"]
    E --> M
    K --> M
    B --> N["write_diff_report\n(schema.py v0.2)"]
    G --> N
    I --> N
    L --> N
    M --> N
    N --> O["report.json + report.md"]

    C --> OPT["optimize_qdq_model\n(optimizer.py: 4-recipe sweep\n+ score_marginal_sensitivity)"]
    A --> OPT
    OPT --> OPT_OUT["model_best.onnx + policy_best.json\n+ sweep_results.json + optimization_report.md"]

    K -.-> EV["eval_coco_map.py\n(held-out val2017 mAP)"]
    OPT_OUT -.-> EV
    E -. "IPC contract v1.0" .-> P["hailo_adapter.py\n(subprocess bridge)"]
```

---

## Repository Layout

```text
qaas_engine/
├── qaas/
│   ├── cli.py                  # Typer CLI: `qaas analyze`, `qaas run`, `qaas optimize`
│   ├── analyzer/graph_info.py  # ONNX checker, opset/shape/risky-op summary
│   ├── quant/
│   │   ├── calib.py            # Calibration loader, letterbox_rgb & synthetic fallback
│   │   ├── streaming_calib.py  # Constant-memory two-pass streaming percentile cache builder
│   │   ├── sensitivity.py      # QDQ tracing, topology, nmse/sqnr, head breakdown, marginal scorer
│   │   ├── policy.py           # Fusion-safe policy, outliers, head-tail & block groups
│   │   └── optimizer.py        # A8W8/A16W8/streaming sweep + block-level greedy loop
│   ├── backends/
│   │   ├── base.py             # TargetBackend protocol & BenchmarkResult schema
│   │   ├── ort_runner.py       # Thread-pinned CPU ORT latency benchmarking
│   │   └── hailo_adapter.py    # Env-configurable Hailo DFC subprocess bridge
│   └── report/schema.py        # report.json (schema 0.2) & report.md writer
├── scripts/
│   ├── sample_calib.py         # Stratified COCO/local calibration sampler
│   ├── eval_coco_map.py        # Pure-NumPy held-out COCO val2017 mAP evaluator
│   ├── hailo_compile_worker.py # Isolated Hailo DFC worker (contract v1.0, lazy SDK import)
│   └── agy_sensitivity.sh      # Sensitivity verification / workflow helper
├── tests/
│   ├── test_sensitivity_mapping.py
│   ├── test_hardening.py
│   ├── test_qdq_phases.py
│   ├── test_gaps_fixes.py
│   └── test_accuracy_upgrades.py
├── docs/
│   ├── design.md               # Living technical design document
│   ├── contracts/
│   │   ├── sensitivity_contract.md
│   │   └── hailo_worker_contract.md
│   └── reports/
│       ├── architecture_review.md
│       └── implementation_plan.md
├── models/                     # chain_conv.onnx, yolov8n.onnx, yolo11n.onnx, manifest.json tracked
├── calib_imgs/                 # Local calibration images (gitignored)
├── runs/                       # Run artifacts & manifests (gitignored)
└── pyproject.toml
```

---

## Installation & Setup

Requires **Python `>=3.10`**.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -e ".[dev]"
```

Core dependencies: `numpy`, `onnx`, `onnxruntime`, `pillow`, `rich`, `typer`. Dev optional dependency: `pytest`.

---

## Quickstart

### 1. Build a Diversified Calibration Set

Sample 64 deterministic images across `(brightness, density)` buckets (`dark`/`mid`/`bright` × `sparse`/`medium`/`crowded`) with COCO category coverage and dHash deduplication (store the dataset pool outside the repo):

```bash
.venv/bin/python scripts/sample_calib.py \
  --images-dir ~/datasets/coco2017/val2017 \
  --annotations ~/datasets/coco2017/annotations/instances_val2017.json \
  --out-dir calib_imgs \
  --manifest-dir runs/calib \
  --count 64 --seed 42 --min-hamming 8 --clean
```

Outputs `calib_imgs/`, `runs/calib/calib_manifest.json`, and `runs/calib/calib_sha256.txt` (all gitignored).

> **Split hygiene:** Never mix calibration images into accuracy/mAP test splits. Exclude the `image_id` entries recorded in `runs/calib/calib_manifest.json` from any `val2017` evaluation.

### 2. Inspect an ONNX Graph

```bash
.venv/bin/qaas analyze models/yolo11n.onnx
```

### 3. Run Quantization, Sensitivity Profiling & Diff Report

```bash
.venv/bin/qaas run models/yolo11n.onnx calib_imgs \
  --out-dir runs/yolo11n_real \
  --samples 64 \
  --letterbox \
  --ranking-metric nmse \
  --max-probe-batches 8 \
  --top-k-exclude 10 \
  --runs 50 \
  --warmup 10 \
  --threads 4
```

If `calib_imgs/` is empty or missing, `qaas run` logs an explicit warning and falls back to synthetic uniform `[0, 1)` frames marked `"calibration_source": "synthetic"` in `report.json`.

### 4. Optimize PTQ Recipe & Mixed-Precision Policy

```bash
.venv/bin/qaas optimize models/yolov8n.onnx calib_imgs \
  --out-dir runs/yolov8n_opt \
  --samples 64 \
  --letterbox \
  --ranking-metric nmse \
  --candidate-pool 10 \
  --max-exclude 5 \
  --runs 50 \
  --warmup 10 \
  --threads 4
```

### 5. Evaluate Held-Out COCO `val2017` mAP

```bash
.venv/bin/python scripts/eval_coco_map.py \
  --models models/yolov8n.onnx runs/yolov8n_opt/model_best.onnx \
  --images-dir ~/datasets/coco2017/val2017 \
  --annotations ~/datasets/coco2017/annotations/instances_val2017.json \
  --exclude-manifest runs/calib/calib_manifest.json \
  --threads 4
```

---

## CLI Reference

### `qaas run`

| Option | Default | Description |
|---|---:|---|
| `--out-dir` | `runs/latest` | Output directory for models, diagnostics, policy, and reports |
| `--samples` | `32` | Number of calibration samples (`>= 1`) |
| `--top-k-exclude` | `10` | Max nodes excluded in mixed-precision policy (`>= 0`) |
| `--runs` | `100` | Timed benchmark iterations per variant (`>= 1`) |
| `--warmup` | `15` | Untimed warmup iterations per variant (`>= 0`) |
| `--threads` | `min(4, cpu_count)` | ORT `intra_op_num_threads` (`0` = ORT default) |
| `--imgsz` | `640` | Fallback spatial size for dynamic dims (batch axis defaults to `1`) |
| `--per-channel` | `False` | Enable per-channel weight quantization |
| `--calibrate-method` | `MinMax` | `MinMax`, `Entropy`, `Percentile`, or `Distribution` |
| `--max-probe-batches` | `8` | Max batches evaluated during sensitivity & output drift scoring |
| `--output-chunk-size` | `0` | Score sensitivity outputs in chunks of `N` pairs (`0` = single pass) |
| `--letterbox` | `False` | Use aspect-preserving YOLO letterbox preprocessing |
| `--ranking-metric` | `cosine` | Sensitivity ranking metric: `cosine`, `mse`, `nmse`, or `sqnr` |
| `--min-mse` | `0.0` | Ignore rows below this MSE when excluding nodes |
| `--exclude-op-types` | `""` | Comma-separated op-type allowlist for exclusions (e.g. `Conv,MatMul`) |
| `--prefer-fp32-producer` | `False` | Exclude FP32 `producer_node` instead of QDQ-transparent `quant_producer_node` |
| `--exclude-head-tail` | `False` | Keep detected post-`Conv` decode tail nodes in FP32 |

### `qaas optimize`

| Option | Default | Description |
|---|---:|---|
| `--out-dir` | `runs/opt` | Output directory for best model, policy, sweep JSON, and report |
| `--samples` | `64` | Number of calibration samples (`>= 1`) |
| `--imgsz` | `640` | Fallback spatial size for dynamic inputs |
| `--letterbox` | `True` | Use aspect-preserving YOLO letterbox preprocessing |
| `--max-probe-batches` | `8` | Max batches used for drift scoring |
| `--output-chunk-size` | `0` | Score Stage-1 sensitivity outputs in chunks of `N` pairs (`0` = single pass) |
| `--candidate-pool` | `10` | Stage-1 candidate nodes passed to marginal scoring |
| `--max-exclude` | `5` | Max greedy marginal exclusions |
| `--min-improvement` | `1e-5` | Minimum composite drift improvement required to accept a node |
| `--target-composite` | `0.0` | Early-stop composite drift target |
| `--ranking-metric` | `nmse` | Stage-1 metric: `cosine`, `mse`, `nmse`, or `sqnr` |
| `--exclude-op-types` | `""` | Comma-separated op-type allowlist for candidates |
| `--include-histogram-methods` | `False` | Also sweep `Entropy`/`Percentile` (high RAM on `640×640`; avoid on `<= 4 GiB` WSL2 VMs) |
| `--include-a16w8` | `True` | Include `A16W8` (`QUInt16` act / `QInt8` wt) PTQ recipes |
| `--include-streaming-percentile` | `True` | Include constant-memory streaming `p99.9` clipping recipes |
| `--block-grouping` | `True` | Use coherent block/SiLU/outlier exclusion groups in Stage 3 |
| `--patience` | `3` | Consecutive rejected candidates before stopping greedy loop |
| `--runs` | `50` | Benchmark iterations for FP32 vs. best model |
| `--warmup` | `10` | Warmup iterations for benchmarking |
| `--threads` | `4` | ORT `intra_op_num_threads` (`0` = ORT default) |

---

## Output Artifacts

### `qaas run`

| File | Description |
|---|---|
| `calibration.cache` | ORT calibration cache reused across both `quantize_static` calls |
| `model_int8.onnx` | Full INT8 QDQ PTQ model (`QUInt8` activations, `QInt8` weights) |
| `sensitivity_rows.json` | Full ranked list of scored tensors with metrics and producer/consumer provenance |
| `sensitivity_diagnostics.json` | Topology flags, matched/unmapped/skipped/`partial_batch_issues`, ignored tensor groups |
| `policy.json` | `exclusion_strategy`, `excluded_nodes`, and `top_sensitive_tensors` |
| `model_mixed.onnx` | Re-quantized QDQ model excluding `policy["excluded_nodes"]` |
| `report.json` | Schema `0.2` machine-readable report (graph, benchmarks, diagnostics summary, drift, calibration, runtime) |
| `report.md` | Human-readable summary report with latency, output drift (`NMSE`/`SQNR`/head breakdown), and top tensors |

### `qaas optimize`

| File | Description |
|---|---|
| `model_best.onnx` | Best QDQ model across the PTQ sweep and accepted greedy marginal exclusions |
| `policy_best.json` | Winning recipe metadata, final `excluded_nodes`, `head_tail_detected`, and `stop_reason` |
| `sensitivity_rows.json` | Stage-1 cumulative sensitivity rows computed on the winning PTQ recipe |
| `sensitivity_diagnostics.json` | Stage-1 topology & matching diagnostics |
| `sweep_results.json` | Full sweep entries, candidate pool, greedy iteration log, calibration, and benchmark stats |
| `optimization_report.md` | Human-readable summary table of outer sweep recipes and inner greedy loop decisions |

---

## Verified Baseline Results (CPU ORT `1.32.0`)

| Run | Calibration | Threads | FP32 `p50 / p99` (ms) | INT8 `p50 / p99` (ms) | Mixed `p50 / p99` (ms) | Sizes FP32 / INT8 / Mixed (MB) | `output` Drift (INT8 → Mixed) |
|---|---|---:|---:|---:|---:|---|---|
| `runs/smoke` | 32 synthetic | auto | 0.086 / 0.343 | 0.103 / 0.443 | 0.132 / 0.178 | 0.002 / 0.001 / 0.001 | `1e-06` → `1e-06` |
| `runs/chain` | 32 synthetic | auto | 0.308 / 4.358 | 0.199 / 0.281 | 0.181 / 0.295 | 0.011 / 0.004 / 0.011 | `0.000173` → `0.0` |
| `runs/yolo11n_real` | 64 real COCO (`stretch_rgb_0_1`) | 4 | 77.175 / 105.291 | 63.262 / 79.168 | 54.379 / 78.707 | 10.244 / 2.983 / 3.121 | `0.001212` → `0.00121` (MSE `8.568345` → `8.552416`) |
| `runs/yolov8n_real` | 64 real COCO (`stretch_rgb_0_1`) | 4 | 110.388 / 124.577 | 65.959 / 92.391 | 62.441 / 83.923 | 12.23 / 3.434 / 3.604 | `0.000776` → `0.000803` (MSE `5.518684` → `5.718114`) |

> Note: `runs/yolo11n_real` and `runs/yolov8n_real` predate `--letterbox`, `nmse`/`sqnr_db`, `--exclude-head-tail`, and `qaas optimize`.

### Two-Stage Optimizer & Held-Out COCO `val2017` `mAP` (`500` images, excluding `64` calib IDs)

| Model | Variant | `mAP50` | `mAP50-95` | `ΔmAP50 / ΔmAP50-95` | Size (MB) | Box / Class SQNR |
|---|---|---:|---:|---:|---:|---|
| **`YOLOv8n`** | FP32 (`models/yolov8n.onnx`) | `0.53229` | `0.38734` | — | `12.230` | — |
| **`YOLOv8n`** | `v1` (`a8w8` + head FP32, `runs/yolov8n_opt`) | `0.48387` | `0.34502` | `-0.04842 / -0.04232` | `3.497` | `28.8 / 13.2 dB` |
| **`YOLOv8n`** | **`v2`** (`a16w8` + `cv3` FP32, `runs/yolov8n_v2`) | **`0.53215`** | **`0.38611`** | **`-0.00014 / -0.00123`** | **`4.939`** | **`38.9 / 25.3 dB`** |
| **`YOLO11n`** | FP32 (`models/yolo11n.onnx`) | `0.57273` | `0.41958` | — | `10.244` | — |
| **`YOLO11n`** | `v1` (`a8w8` + head FP32, `runs/yolo11n_opt`) | `0.49439` | `0.34894` | `-0.07834 / -0.07064` | `3.151` | `27.8 / 13.9 dB` |
| **`YOLO11n`** | **`v2`** (`a16w8` + `attn` FP32, `runs/yolo11n_v2`) | **`0.56995`** | **`0.41608`** | **`-0.00278 / -0.00350`** | **`3.257`** | **`40.3 / 21.7 dB`** |

- **`YOLOv8n` `v2`** retains **99.97%** of FP32 `mAP50` and **99.68%** of `mAP50-95` at **2.48× smaller size**.
- **`YOLO11n` `v2`** retains **99.51%** of FP32 `mAP50` and **99.17%** of `mAP50-95` at **3.15× smaller size**; `detect_weight_bias_outliers` automatically flagged `/model.10/m/m.0/attn/qkv/conv/Conv` (ratio `5.97e10`).
- *Portability note:* ORT auto-upgrades opset `17 → 21` for `QUInt16` QDQ nodes—verify 16-bit activation/opset support per target NPU. *(Earlier `200`-image `model_int8.onnx` without head FP32 collapsed to `0.00000 mAP50`.)*

### Pure `A8W8` Clipping Comparison (`a8w8_minmax` vs `a8w8_p999` vs `a8w8_p9999_safe`, `500` held-out COCO `val2017` images)

For NPUs without `A16W8` support (pure `QUInt8/QInt8` per-channel + decode tail FP32, identical model sizes `3.497 MB` / `3.151 MB`):

| Model | Pure `A8W8` Recipe | `mAP50` | `mAP50-95` | `Δ` vs `a8w8_minmax` | Box / Class SQNR | Composite (↓) |
|---|---|---:|---:|---|---|---:|
| **`YOLOv8n`** | `a8w8_minmax` PTQ | `0.48835` | `0.34613` | — | `28.85 / 13.19 dB` | `0.046802` |
| **`YOLOv8n`** | `a8w8_p999` PTQ | `0.46965` | `0.32995` | `-0.01870 / -0.01618` | `30.20 / 6.87 dB` | `0.114179` |
| **`YOLOv8n`** | `a8w8_p999` + `cv3` FP32 (`4.939 MB`) | `0.48433` | `0.34520` | `-0.00402 / -0.00093` | `30.20 / 10.04 dB` | `0.057688` |
| **`YOLOv8n`** | `a8w8_p9999` PTQ | `0.49052` | `0.34868` | `+0.00217 / +0.00255` | `32.18 / 10.66 dB` | `0.049673` |
| **`YOLOv8n`** | **`a8w8_p9999_safe` PTQ** | **`0.49279`** | **`0.35336`** | **`+0.00444 / +0.00723`** | **`32.18 / 12.87 dB`** | **`0.030752`** |
| **`YOLO11n`** | `a8w8_minmax` PTQ | `0.49439` | `0.34894` | — | `27.79 / 13.92 dB` | `0.033900` |
| **`YOLO11n`** | `a8w8_p999` PTQ | `0.47305` | `0.32496` | `-0.02134 / -0.02398` | `30.66 / 7.67 dB` | `0.096461` |
| **`YOLO11n`** | `a8w8_p999` + `cv3` FP32 (`3.416 MB`) | `0.48426` | `0.34066` | `-0.01013 / -0.00828` | `30.76 / 12.78 dB` | `0.042195` |
| **`YOLO11n`** | `a8w8_p9999` PTQ | `0.49891` | `0.35622` | `+0.00452 / +0.00728` | `28.80 / 13.56 dB` | `0.029509` |
| **`YOLO11n`** | **`a8w8_p9999_safe` PTQ** | **`0.50311`** | **`0.35781`** | **`+0.00872 / +0.00887`** | **`28.83 / 16.21 dB`** | **`0.025034`** |

- **Why naive `p99.9` hurts pure `A8W8`:** `<0.05%` of YOLO `cv3.*.2/Conv_output_0` classification logits are positive (`>0.0`), so `p99.9` clamps their upper bound from `+2.17…+3.73` down to `0.0` (and clips `YOLO11n` `attn/Softmax` `[0, 0.864] → [0, 0.116]`), degrading `mAP50` by `1.9–2.1 pts` despite improving Box SQNR (`+1.4` to `+2.9 dB`).
- **Fix (`a8w8_p9999_safe`):** Gentler `p99.99` (`4096` bins) with `unclipped_substrings=("cv3", "Softmax", "/attn/")` improves pure `A8W8` over `MinMax` by **`+0.44` to `+0.87 pts mAP50`** and **`+0.72` to `+0.89 pts mAP50-95`** (cutting the `mAP50-95` drop by `12.6%–17.5%`) with zero extra FP32 layers.

---

## Hailo DFC Worker Isolation

Hailo Dataflow Compiler (DFC) dependencies live in a separate Python environment invoked through [`compile_hef_via_hailo_venv`](qaas/backends/hailo_adapter.py) under [hailo_worker_contract.md](docs/contracts/hailo_worker_contract.md) (`1.0`).

- **Environment variables:**
  - `HAILO_VENV_PYTHON` (default: `~/hailo_ws/hailo_venv/bin/python`)
  - `HAILO_WORKER_SCRIPT` (default: `<repo_root>/scripts/hailo_compile_worker.py`)
- Returns `status: "skipped"` when the venv or worker script is not yet installed, enforces `timeout_s=1800`, validates input ONNX and output `.hef` existence, and parses structured JSON status output.
- [scripts/hailo_compile_worker.py](scripts/hailo_compile_worker.py) implements the worker side with lazy `hailo_sdk_client` imports (verified via IPC round-trip tests; ready to run once `hailo_venv` is populated).

---

## Testing & Verification

```bash
.venv/bin/python -m py_compile \
  qaas/quant/sensitivity.py qaas/quant/policy.py qaas/quant/calib.py \
  qaas/quant/optimizer.py qaas/report/schema.py qaas/backends/base.py \
  qaas/backends/ort_runner.py qaas/backends/hailo_adapter.py qaas/cli.py \
  scripts/sample_calib.py scripts/eval_coco_map.py
.venv/bin/python -m pytest -v tests/
./scripts/agy_sensitivity.sh verify
```

Current suite status: **42 passed**.

---

## Next Steps

1. **Prepare multi-hardware exports:** Generate `simplify=True` folded `yolov8n.onnx` and optional split-head (6-output) variants for Hailo, TI TIDL, Qualcomm QNN, and NVIDIA TensorRT (confirming opset 21 / `QUInt16` support per target; use `a8w8_p9999_safe` where only pure `A8W8` is supported).
2. **Scale held-out COCO `val2017` evaluation:** Evaluate `1,000+` (or all `4,936` non-calibration) `val2017` images before cross-vendor handoff.
3. **Run Hailo worker in `hailo_venv`:** Install Hailo DFC inside `~/hailo_ws/hailo_venv` and run [scripts/hailo_compile_worker.py](scripts/hailo_compile_worker.py) against `models/yolov8n.onnx` and `models/yolo11n.onnx`.
4. **Add run comparison helper:** Add `qaas compare <run_a> <run_b>` to diff `report.json`, `sweep_results.json`, and `eval_map.json`.

---

## Design, Contracts & Reviews

- [design.md](docs/design.md) — living technical design reference for all subsystems and workflows
- [sensitivity_contract.md](docs/contracts/sensitivity_contract.md) — entry points, metrics, provenance keys, diagnostics schema, and matching invariants
- [hailo_worker_contract.md](docs/contracts/hailo_worker_contract.md) — versioned subprocess CLI & JSON result contract (`1.0`)
- [architecture_review.md](docs/reports/architecture_review.md) — dated `4c8c2b0` architecture review snapshot and `yolo11n.onnx` audit
