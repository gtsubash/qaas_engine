---
marp: true
theme: default
paginate: true
size: 16:9
backgroundColor: #070b14
color: #f1f5f9
style: |
  section {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    padding: 46px 56px;
  }
  h1, h2 { color: #ffffff; letter-spacing: -0.02em; }
  h3 { color: #38bdf8; }
  strong { color: #ffffff; }
  code { background: #111c33; color: #7dd3fc; padding: 2px 6px; border-radius: 4px; }
  table { font-size: 0.78em; width: 100%; border-collapse: collapse; }
  th { color: #38bdf8; border-bottom: 2px solid #0284c7; text-align: left; }
  td { border-bottom: 1px solid #1e293b; color: #cbd5e1; }
  blockquote { border-left: 4px solid #10b981; padding-left: 14px; color: #a7f3d0; }
---

# QaaS Engine by EdgeAILabz
## Ship Python AI to Embedded Silicon in Weeks, Not Quarters.

**Hardware-Agnostic Deep Learning Quantization, Sensitivity Diagnostics & Automated Python-to-C++ Embedded Porting**

- **99.97% FP32 COCO `mAP50` Retained** on `YOLOv8n` (`2.48×` smaller)
- **99.51% FP32 COCO `mAP50` Retained** on `YOLO11n` (`3.15×` smaller)
- **+0.89 pt `mAP50-95`** on Pure INT8 (`A8W8`) NPUs via Safe-Tail `p99.99` (zero extra FP32 layers)
- **Full-Stack Vision:** Automated, parity-verified **Python → Modern C++17/20** embedded application porting

<!--
Speaker Notes:
Open with the core commercial pain: AI teams build working prototypes in Python in days, then lose 3-6 months fighting quantization accuracy collapse, fragmented vendor NPU toolchains, and manual C++ rewrites. QaaS Engine solves deep-learning quantization today and extends to full Python-to-C++ embedded application porting.
-->

---

## 02 · The Market Problem
### Why Embedded AI Stalls Between Prototype & Production

1. **Silent Quantization Collapse**
   - Naive INT8 PTQ on YOLO collapses to **`0.000 mAP50`** when decode tails are quantized.
   - Extreme weight/bias scale outliers (e.g., `YOLO11n` attention ratio **`5.97 × 10¹⁰`**) destroy accuracy.
   - Standard percentile clipping clamps sparse positive object logits to `0.0`.
2. **Fragmented NPU Toolchains & Vendor Lock-In**
   - Hailo DFC, Qualcomm QNN, TI TIDL, NVIDIA TensorRT, and Rockchip RKNN each demand custom scripts, opsets, and precision rules (`A16W8` vs. pure `A8W8`).
3. **The "Python Wall" on Edge Devices**
   - Even after porting weights, camera ingest, letterbox, NMS, trackers, and control logic stay stuck in Python (**500 MB–2 GB RAM**, GIL jitter, fragile virtualenvs).

> **Bottom Line:** Teams need an end-to-end, accuracy-verified path from Python AI prototype to native C++ edge binaries (**3–6 months → 2–4 weeks**).

<!--
Speaker Notes:
Emphasize that porting the neural network is only ~20-30% of shipping an embedded AI product. The remaining 70% is eliminating Python from the edge runtime without introducing silent accuracy bugs.
-->

---

## 03 · The Solution
### One Unified Platform: Model Optimization + Full Python-to-C++ Porting

| Pillar 1 · Production Today (`QaaS Core`) | Pillar 2 · Platform Extension (`QaaS AppPort C++`) |
|---|---|
| **Hardware-Agnostic Quantization & Audit** | **Full Python-to-C++17/20 Application Porting** |
| ONNX graph & risky-op audit (`Einsum`, `GridSample`, `NMS`, `Resize`) | Translates Python/NumPy/OpenCV pre-proc, decode, NMS, trackers & app logic |
| Single-pass `float64` QDQ sensitivity (`NMSE`/`SQNR`, Box vs. Class split) | Zero-copy V4L2/GStreamer DMA + ARM NEON/AVX SIMD C++ kernels |
| Dual-target Pareto sweep: near-lossless `A16W8` + pure-`A8W8` safe-tail `p99.99` | Native NPU C++ API binding (`ORT C++`, `HailoRT`, `TensorRT`, `QNN`) |
| Isolated NPU compiler IPC (Hailo DFC v1.0 ready; zero vendor lock-in) | Automated **Golden Parity Harness** proving `Python App == C++ Binary` |

<!--
Speaker Notes:
Clearly separate what is shipped and verified today (Pillar 1) from the strategic expansion into full Python-to-C++ application porting (Pillar 2)—showing how both share the exact same contract-first numerical parity backbone.
-->

---

## 04 · How QaaS Engine Works Today
### Automated, Auditable 5-Stage Quantization Pipeline

```mermaid
flowchart LR
    S1["1. ONNX Audit\n(qaas analyze:\nopsets, risky ops, outliers)"] --> S2["2. Stratified Calib\n(brightness x density,\ndHash, SHA-256 manifest)"]
    S2 --> S3["3. QDQ Sensitivity\n(float64 NMSE/SQNR,\nBox vs Class, fusion-safe)"]
    S3 --> S4["4. 2-Stage Optimizer\n(A8W8 / p99.99 Safe / A16W8\n+ block grouping & rollback)"]
    S4 --> S5["5. Verify & Export\n(held-out COCO mAP,\nHailo/NPU IPC, C++ parity)"]
```

- **Zero-Leak Split Governance:** Calibration IDs are SHA-256 hashed and automatically excluded from held-out evaluation.
- **Low-RAM Execution:** Constant-memory two-pass streaming histogram calibration runs cleanly on **4 GB RAM** hosts where ORT Entropy OOMs.
- **Contract-Tested Reliability:** **42 automated unit & contract tests** guarding topology parity, fusion safety, and IPC boundaries.

<!--
Speaker Notes:
Highlight that every run outputs machine-readable JSON + human-readable Markdown audit reports, making QaaS Engine directly usable in CI/CD pipelines and regulated industrial/automotive reviews.
-->

---

## 05 · Verified Accuracy Proof
### Held-Out COCO `val2017` Benchmarks (`500` images, `seed=42`, excluding `64` calib IDs)

| Model | Variant | `mAP50` | `mAP50-95` | `Δ` vs FP32 | Size (MB) | Box / Class SQNR |
|---|---|---:|---:|---|---:|---|
| **`YOLOv8n`** | FP32 Baseline | `0.53229` | `0.38734` | — | `12.23` | — |
| **`YOLOv8n`** | Naive INT8 PTQ *(no head protection)* | `0.00000` | `0.00000` | Collapsed | `3.43` | `26.8 / 0.0 dB` |
| **`YOLOv8n`** | Pure `A8W8` MinMax | `0.48835` | `0.34613` | `-0.0439 / -0.0412` | `3.50` | `28.9 / 13.2 dB` |
| **`YOLOv8n`** | **QaaS Pure `A8W8 p99.99 Safe`** | **`0.49279`** | **`0.35336`** | **`+0.0044 / +0.0072` vs MinMax** | **`3.50`** | **`32.2 / 12.9 dB`** |
| **`YOLOv8n`** | **QaaS `v2` (`A16W8` + `cv3` FP32)** | **`0.53215`** | **`0.38611`** | **`99.97% / 99.68%` retained** | **`4.94`** | **`38.9 / 25.3 dB`** |
| **`YOLO11n`** | FP32 Baseline | `0.57273` | `0.41958` | — | `10.24` | — |
| **`YOLO11n`** | Pure `A8W8` MinMax | `0.49439` | `0.34894` | `-0.0783 / -0.0706` | `3.15` | `27.8 / 13.9 dB` |
| **`YOLO11n`** | **QaaS Pure `A8W8 p99.99 Safe`** | **`0.50311`** | **`0.35781`** | **`+0.0087 / +0.0089` vs MinMax** | **`3.15`** | **`28.8 / 16.2 dB`** |
| **`YOLO11n`** | **QaaS `v2` (`A16W8` + `attn` FP32)** | **`0.56995`** | **`0.41608`** | **`99.51% / 99.17%` retained** | **`3.26`** | **`40.3 / 21.7 dB`** |

<!--
Speaker Notes:
Every metric on this slide is real, verified on held-out COCO val2017 images using scripts/eval_coco_map.py. Emphasize that we maximize accuracy across BOTH NPU classes: A16W8-capable NPUs (99.5-99.97% retention) and pure INT8 A8W8 NPUs (+0.72 to +0.89 AP gain at zero size cost).
-->

---

## 06 · Deep-Tech Differentiator
### Diagnostic Quantization Intelligence vs. Black-Box Tools

- **Automatic Weight/Bias Explosion Catching:**
  - `detect_weight_bias_outliers()` flagged `YOLO11n`'s `/model.10/m/m.0/attn/qkv/conv/Conv` (bias/scale ratio **`5.97 × 10¹⁰`**) automatically.
  - Semantic block grouping excludes coherent `attn`, `cv3`, and SiLU triplet blocks without shattering QDQ alignment.
- **Breakthrough for Pure-INT8 (`A8W8`) NPUs — Safe-Tail `p99.99`:**
  - **Root cause diagnosed:** `<0.05%` of YOLO `cv3.*.2` logits are positive (`>0.0`); global `p99.9` clipped all positive detections to `0.0`, losing `1.9–2.1 pts mAP50`.
  - **Surgical fix:** `a8w8_p9999_safe` clips backbone/neck outliers at `99.99%` (`4096` bins) while retaining exact `MinMax` on sparse `cv3`, `Softmax`, and `/attn/` tails—cutting `mAP50-95` drop by **12.6%–17.5%** at **zero extra FP32 layers**.
- **Fusion-Safe Policies + Revert-on-Regression:**
  - Excludes parent compute nodes (`quant_producer`) rather than fused activations, and automatically reverts any candidate that regresses end-to-end drift.

<!--
Speaker Notes:
This slide builds credibility with CTOs and Principal ML/Embedded Engineers. It proves QaaS Engine isn't just a thin wrapper around ONNX Runtime—it solves real failure modes that trap teams for weeks.
-->

---

## 07 · Strategic Expansion
### Beyond the Model: Full Python-to-C++ Embedded Application Porting

```mermaid
flowchart TD
    subgraph PY["Python Prototype Stack (High RAM · GIL Jitter · Fragile Venvs)"]
        P1["cv2 / PIL Camera I/O"] --> P2["NumPy Pre-Proc\n(Letterbox / Normalize)"]
        P2 --> P3["PyTorch / ORT-Python\n(FP32 / Unverified PTQ)"]
        P3 --> P4["Python NMS, Tracker\n& Business Logic"]
    end

    PY -->|"QaaS Engine: Automated Quantization + Python->C++ Synthesis + Golden Parity"| CPP

    subgraph CPP["Production Embedded C++17/20 Stack (Zero-GIL · <50 MB RAM · Deterministic p99)"]
        C1["Zero-Copy Ingest\n(V4L2 / GStreamer / DMA)"] --> C2["SIMD C++ Kernels\n(ARM NEON / AVX Arena)"]
        C2 --> C3["NPU Native C++ API\n(HailoRT / TRT / QNN / ORT)"]
        C3 --> C4["Native C++17 App\n(Decode, NMS, ROS2/CAN/MQTT)"]
    end
```

> **Unified Value Proposition:** Teams keep innovating fast in Python; **QaaS** compiles both the *neural network* and the *surrounding application* into verified, real-time embedded C++.

<!--
Speaker Notes:
Bridge from today's model optimization engine to the full product vision: customers don't ship ONNX files to factories, drones, or cars—they ship complete embedded C++ applications.
-->

---

## 08 · How Python-to-C++ Porting Works
### Contract-First Translation With Automated Golden Parity

1. **Analyze & Decompose**
   - Profile Python AST, NumPy/OpenCV ops, memory allocations, and control flow.
   - Partition into **Model Graph**, **Pre/Post Compute Kernels**, and **Application State / I/O**.
2. **Synthesize Idiomatic C++17/20**
   - Map vision primitives (`letterbox`, color conversion, DFL decode, class-aware NMS, Kalman/ByteTrack) to pre-verified NEON/AVX C++ libraries.
   - Generate clean, readable RAII C++17 glue bound to a unified `InferenceBackend` interface.
3. **Golden Numerical Parity Verification**
   - Capture reference tensors, boxes, track IDs, and state outputs from the Python reference app.
   - Gate every C++ build on automated **SQNR / NMSE**, box IoU, and **mAP delta** parity checks.
4. **Cross-Compile & Edge Telemetry**
   - Emit CMake / Yocto / ROS2 toolchains for `aarch64` & `x86_64` with automated HIL `p50`/`p95`/`p99` latency & peak RSS diff reports.

<!--
Speaker Notes:
Stress that QaaS produces clean, human-maintainable C++17 code that embedded teams can own, audit, and even take down a MISRA compliance path—not unreadable obfuscated transpiler output.
-->

---

## 09 · Target Markets & Multi-Silicon Ecosystem

### High-Value Verticals
- **Industrial Vision & Smart Factory:** High-speed defect/PCB inspection on edge IPCs & smart cameras (`<15 ms` deterministic p99, zero Python on factory floor).
- **Robotics, AMRs & Drones:** Low-SWaP `aarch64` + NPU perception nodes integrating natively with C++ ROS2 and real-time control loops.
- **Smart Retail & Security Edge Boxes:** Multi-stream analytics on Hailo-8, RK3588, and Jetson Orin Nano maximizing FPS/watt via pure `A8W8`/`A16W8` + C++ zero-copy pipelines.
- **Automotive ADAS & MedTech:** Regulated teams requiring SHA-256 calibration provenance, held-out accuracy reports, and auditable C++ code.

### Multi-Silicon Target Matrix *(Core Engine = 0 Vendor Dependencies)*

| Target Silicon / Runtime | Preferred Precision | Adapter Status | C++ Runtime Target |
|---|---|---|---|
| **CPU ONNX Runtime** (`x86_64` / `aarch64`) | `A16W8` & `A8W8 Safe` | **Verified Today** | ORT C++ API + NEON/AVX |
| **Hailo-8 / Hailo-10** (Hailo DFC) | `A16W8` / `A8W8` | **IPC Worker v1.0 Ready** | HailoRT C++ Async API |
| **NVIDIA Jetson / Orin** (TensorRT) | INT8 / FP16 Mixed | Phase 2 Adapter | TensorRT C++ / DeepStream |
| **Qualcomm QNN / TI TIDL / Rockchip RKNN** | `A16W8` (QNN/TIDL) · `A8W8 Safe` (RKNN) | Phase 2–3 Adapters | Native Vendor C++ SDKs |

<!--
Speaker Notes:
Position hardware-agnosticism as a BOM & supply-chain hedge: if chip availability or pricing changes, customers re-target a new NPU without rewriting their Python-to-C++ application.
-->

---

## 10 · Competitive Positioning
### Why Embedded AI Teams Choose QaaS Engine

| Capability | Manual Porting *(In-House / Agencies)* | Vendor NPU SDKs *(TRT / DFC / QNN / TIDL)* | **QaaS Engine Platform** |
|---|---|---|---|
| **Time to Production Edge** | 3–6 months | 4–8 weeks *(model only)* | **2–4 weeks *(model + C++ app)*** |
| **Multi-Silicon Portability** | Full rewrite per chip | Locked to 1 vendor | **Hardware-agnostic core + isolated bridges** |
| **Accuracy Root-Cause** | Ad-hoc debugging | Black-box PTQ failures | **Box/Class SQNR, outlier scan & rollback** |
| **Pure-INT8 (`A8W8`) Accuracy** | Manual trial & error | Generic MinMax / Entropy | **Safe-tail `p99.99` (+0.89 AP, 0 FP32 layers)** |
| **Full Python → C++ Porting** | Slow manual rewrite | Not covered | **Automated C++17 synthesis + golden parity** |
| **Audit & Split Governance** | Ad-hoc | None built-in | **SHA-256 manifests + held-out mAP reports** |

<!--
Speaker Notes:
We are not fighting TensorRT or Hailo DFC—we sit cleanly upstream and wrap them via isolated adapters, solving the accuracy diagnostics and full Python-to-C++ application porting gaps that silicon vendors don't cover.
-->

---

## 11 · Product Roadmap & Commercial Model

### 3-Phase Execution Roadmap
- **Phase 1 — Live Now (`QaaS Core`):** ONNX audit, QDQ sensitivity, outlier detector, `A16W8` & pure-`A8W8` safe-tail `p99.99` optimizer, held-out COCO evaluator, Hailo IPC worker v1.0.
- **Phase 2 — Q2–Q3 (`Multi-NPU + C++ Vision SDK`):** Folded/split-head ONNX exports (Hailo, TensorRT, QNN, TIDL), pre-verified C++17 vision kernels (NEON letterbox, decode, NMS, trackers), Python-vs-C++ Golden Parity CLI.
- **Phase 3 — Q4+ (`QaaS AppPort C++ Studio`):** Automated Python-to-C++17 application synthesis, zero-copy V4L2/GStreamer/ROS2 packaging, and CI/CD hardware-in-the-loop (HIL) gating.

### Go-To-Market Monetization
1. **Porting-as-a-Service (Fixed-Scope NRE):** 2–4 week turnkey sprint to quantize & port a customer's Python AI app to production C++ on their target board.
2. **Enterprise Platform License (Annual ARR):** On-prem CLI, CI/CD accuracy & latency gates, multi-NPU adapters, and C++ runtime SDK.
3. **Silicon & OEM Partner Bundling:** Co-sell accelerator for NPU and embedded SOM vendors to speed up customer board bring-up.

<!--
Speaker Notes:
Highlight the capital-efficient commercial motion: Turnkey NRE porting sprints generate immediate revenue while funding and battle-testing the reusable C++ kernel library that powers the recurring Phase 2-3 platform license.
-->

---

## 12 · Next Steps: 2-Week Proof-of-Value Pilot
### Prove Embedded Accuracy & C++ Porting ROI in 14 Days

**Bring:** 1 Python deep-learning application + validation dataset + target edge hardware.

**Deliverables in 2 Weeks:**
1. **Week 1 — Quantization Audit & Pareto Sweep:** ONNX risk audit, deterministic calibration manifest, sensitivity & outlier report, and `A8W8 Safe` vs. `A16W8` accuracy benchmarks.
2. **Week 2 — Golden Parity & C++ Porting Blueprint:** Held-out accuracy sign-off, Python hotspot profile, native C++17 architecture spec, and target FPS / RAM projection.

### Contact & Live Demo
- **Company:** EdgeAILabz | **Product:** QaaS Engine
- **Email:** `edgeailabz@gmail.com` | **Repo:** `github.com/gtsubash/qaas_engine`

<!--
Speaker Notes:
Close by offering a concrete, low-friction 2-week pilot. Replace the bracketed contact details with your company/contact info before sharing externally.
-->
