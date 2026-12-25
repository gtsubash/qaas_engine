# qaas_engine

Hardware-agnostic **Quantization-as-a-Service (QaaS)** engine for ONNX graph inspection, CPU ONNX Runtime QDQ sensitivity profiling, fusion-safe mixed-precision policy generation, latency benchmarking, and diff reporting—with an isolated subprocess IPC boundary for downstream Hailo DFC compilation.

## Key Features

- **ONNX Graph Analysis (`qaas analyze`):** Inspects IR version, opsets, initializer weight size, input shapes/dynamic axes, top ops, and risky ops (`Einsum`, `GridSample`, `NonMaxSuppression`, `Loop`, `If`, `ScatterND`, `Resize`).
- **Topology-Safe QDQ Sensitivity Profiling:** Scores intermediate activations in single-pass `float64` cosine drift & MSE on CPU ONNX Runtime (`ORT_DISABLE_ALL`), tracing transparently across `QuantizeLinear`/`DequantizeLinear` with 3-tier matching (`exact` → `dq_trace` → `linear_positional`, explicitly blocked on non-linear/multi-branch graphs like `yolo11n.onnx`).
- **Fusion-Safe Mixed-Precision Policy:** Defaults to `quant_producer` resolution so fused activations (e.g., `Relu` fused into `Conv`) exclude the compute op instead of breaking fusion, with optional `exclude_op_types` filtering and `top_k_exclude <= 0` handling.
- **Deterministic Calibration Sampling:** Builds stratified `(brightness, density)` × COCO category calibration sets with 64-bit dHash deduplication, post-copy `PIL.Image.verify()`, and SHA-256 manifests (`scripts/sample_calib.py`).
- **Thread-Pinned WSL2 Benchmarking & Diff Reports:** Reports `min`/`mean`/`std`/`p50`/`p95`/`p99`/`iqr`, artifact sizes, calibration provenance, sensitivity diagnostics summary, and end-to-end `output` drift comparison (`INT8 PTQ` vs `MIXED_QDQ`).
- **Isolated Hailo DFC Bridge:** Keeps `qaas/quant/sensitivity.py`, `policy.py`, `report/schema.py`, and `cli.py` free of Hailo/NPU dependencies; compiler invocations go through `qaas/backends/hailo_adapter.py` under a versioned IPC contract.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["FP32 ONNX Model"] --> B["analyze_onnx\n(graph_info.py)"]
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
    A --> M["OrtRunner.benchmark\n(ort_runner.py)"]
    E --> M
    K --> M
    B --> N["write_diff_report\n(schema.py v0.2)"]
    G --> N
    I --> N
    L --> N
    M --> N
    N --> O["report.json + report.md"]
    E -. "IPC contract v1.0" .-> P["hailo_adapter.py\n(subprocess bridge)"]
```

---

## Repository Layout

```text
qaas_engine/
├── qaas/
│   ├── cli.py                  # Typer CLI: `qaas analyze`, `qaas run`
│   ├── analyzer/graph_info.py  # ONNX checker, opset/shape/risky-op summary
│   ├── quant/
│   │   ├── calib.py            # Calibration loader + metadata & synthetic fallback
│   │   ├── sensitivity.py      # QDQ tracing, topology mapping, drift & diagnostics
│   │   └── policy.py           # Fusion-safe mixed-precision exclusion policy
│   ├── backends/
│   │   ├── base.py             # TargetBackend protocol & BenchmarkResult schema
│   │   ├── ort_runner.py       # Thread-pinned CPU ORT latency benchmarking
│   │   └── hailo_adapter.py    # Env-configurable Hailo DFC subprocess bridge
│   └── report/schema.py        # report.json (schema 0.2) & report.md writer
├── scripts/
│   ├── sample_calib.py         # Stratified COCO/local calibration sampler
│   └── agy_sensitivity.sh      # Sensitivity verification / workflow helper
├── tests/
│   ├── test_sensitivity_mapping.py
│   └── test_hardening.py
├── docs/
│   ├── contracts/
│   │   ├── sensitivity_contract.md
│   │   └── hailo_worker_contract.md
│   └── reports/
│       ├── architecture_review.md
│       └── implementation_plan.md
├── models/                     # chain_conv.onnx tracked; other *.onnx gitignored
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

### 3. Run Full Quantization, Sensitivity Profiling & Diff Report

```bash
.venv/bin/qaas run models/yolo11n.onnx calib_imgs \
  --out-dir runs/yolo11n_real \
  --samples 64 \
  --max-probe-batches 8 \
  --top-k-exclude 10 \
  --runs 50 \
  --warmup 10 \
  --threads 4
```

If `calib_imgs/` is empty or missing, `qaas run` logs an explicit warning and falls back to synthetic uniform `[0, 1)` frames marked `"calibration_source": "synthetic"` in `report.json`.

---

## CLI Reference (`qaas run`)

| Option | Default | Description |
|---|---:|---|
| `--out-dir` | `runs/latest` | Output directory for models, diagnostics, policy, and reports |
| `--samples` | `32` | Number of calibration samples (`>= 1`) |
| `--top-k-exclude` | `10` | Max nodes excluded in mixed-precision policy (`>= 0`) |
| `--runs` | `100` | Timed benchmark iterations per variant (`>= 1`) |
| `--warmup` | `15` | Untimed warmup iterations per variant (`>= 0`) |
| `--threads` | `0` | ORT `intra_op_num_threads` (`0` = ORT default) |
| `--imgsz` | `640` | Fallback spatial size for dynamic dims (batch axis defaults to `1`) |
| `--per-channel` | `False` | Enable per-channel weight quantization |
| `--calibrate-method` | `MinMax` | `MinMax`, `Entropy`, `Percentile`, or `Distribution` |
| `--max-probe-batches` | `8` | Max batches evaluated during sensitivity & output drift scoring |

---

## Output Artifacts

Each `qaas run` writes these files into `--out-dir`:

| File | Description |
|---|---|
| `calibration.cache` | ORT calibration cache reused across both `quantize_static` calls |
| `model_int8.onnx` | Full INT8 QDQ PTQ model (`QUInt8` activations, `QInt8` weights) |
| `sensitivity_rows.json` | Full ranked list of scored tensors with producer/consumer & QDQ provenance |
| `sensitivity_diagnostics.json` | Topology flags, matched/unmapped/skipped/`partial_batch_issues`, ignored tensor groups |
| `policy.json` | `exclusion_strategy`, `excluded_nodes`, and `top_sensitive_tensors` |
| `model_mixed.onnx` | Re-quantized QDQ model excluding `policy["excluded_nodes"]` |
| `report.json` | Schema `0.2` machine-readable report (graph, benchmarks, diagnostics summary, drift, calibration, runtime) |
| `report.md` | Human-readable summary report with latency, output drift, and top sensitive tensors tables |

---

## Verified Baseline Results (CPU ORT `1.32.0`)

| Run | Calibration | Threads | FP32 `p50 / p99` (ms) | INT8 `p50 / p99` (ms) | Mixed `p50 / p99` (ms) | Sizes FP32 / INT8 / Mixed (MB) | Matched / Scored | `output` Drift (INT8 → Mixed) |
|---|---|---:|---:|---:|---:|---|---:|---|
| `runs/smoke` | 32 synthetic | auto | 0.086 / 0.343 | 0.103 / 0.443 | 0.132 / 0.178 | 0.002 / 0.001 / 0.001 | 1 / 1 | `1e-06` → `1e-06` |
| `runs/chain` | 32 synthetic | auto | 0.308 / 4.358 | 0.199 / 0.281 | 0.181 / 0.295 | 0.011 / 0.004 / 0.011 | 2 / 2 | `0.000173` → `0.0` |
| `runs/yolo11n_real` | 64 real COCO `val2017` | 4 | 77.175 / 105.291 | 63.262 / 79.168 | 54.379 / 78.707 | 10.244 / 2.983 / 3.121 | **331 / 331** | `0.001212` → `0.00121` |

`runs/yolo11n_real` completed in **57.03s** wall clock (~**2.08 GB** peak RSS) with `0` unmapped, `0` skipped, and `0` partial-batch issues (`330 dq_trace` + `1 exact`).

---

## Hailo DFC Worker Isolation

Hailo Dataflow Compiler (DFC) dependencies live in a separate Python environment invoked through [`compile_hef_via_hailo_venv`](qaas/backends/hailo_adapter.py) under [hailo_worker_contract.md](docs/contracts/hailo_worker_contract.md) (`1.0`).

- **Environment variables:**
  - `HAILO_VENV_PYTHON` (default: `~/hailo_ws/hailo_venv/bin/python`)
  - `HAILO_WORKER_SCRIPT` (default: `<repo_root>/scripts/hailo_compile_worker.py`)
- Returns `status: "skipped"` when the venv or worker script is not yet installed, enforces `timeout_s=1800`, validates input ONNX and output `.hef` existence, and parses structured JSON status output.

---

## Testing & Verification

```bash
.venv/bin/python -m py_compile \
  qaas/quant/sensitivity.py qaas/quant/policy.py qaas/quant/calib.py \
  qaas/report/schema.py qaas/backends/base.py qaas/backends/ort_runner.py \
  qaas/backends/hailo_adapter.py qaas/cli.py scripts/sample_calib.py
.venv/bin/python -m pytest -v tests/
./scripts/agy_sensitivity.sh verify
```

Current suite status: **20 passed in 1.54s**.

---

## Contracts, Reviews & Roadmap

- [sensitivity_contract.md](docs/contracts/sensitivity_contract.md) — entry points, row provenance keys, diagnostics schema, and matching invariants
- [hailo_worker_contract.md](docs/contracts/hailo_worker_contract.md) — versioned subprocess CLI & JSON result contract (`1.0`)
- [architecture_review.md](docs/reports/architecture_review.md) — full architecture review, verified findings, and prioritized next steps (PTQ sweep with `--per-channel` / `Entropy`, MSE-aware policy ranking, letterbox preprocessing, chunked sensitivity scoring, and Hailo worker implementation)
