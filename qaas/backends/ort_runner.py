from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from qaas.backends.base import BenchmarkResult


def _make_dummy_input(inp_type: str, shape: list[int], rng: np.random.Generator) -> np.ndarray:
    t = inp_type.lower()
    if "float16" in t:
        return rng.random(shape, dtype=np.float32).astype(np.float16)
    if "float" in t or "double" in t:
        dtype = np.float64 if "double" in t else np.float32
        return rng.random(shape, dtype=np.float32).astype(dtype)
    if "uint8" in t:
        return rng.integers(0, 256, size=shape, dtype=np.uint8)
    if "int8" in t:
        return rng.integers(-128, 128, size=shape, dtype=np.int8)
    if "int32" in t:
        return rng.integers(0, 10, size=shape, dtype=np.int32)
    if "int64" in t:
        return rng.integers(0, 10, size=shape, dtype=np.int64)
    if "bool" in t:
        return rng.integers(0, 2, size=shape, dtype=np.uint8).astype(np.bool_)
    raise ValueError(f"Unsupported ORT input tensor type for synthetic benchmark: {inp_type}")


class OrtRunner:
    name = "ort-cpu"

    def benchmark(
        self,
        model_path: str,
        runs: int = 100,
        warmup: int = 15,
        *,
        precision_mode: str = "FP32",
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
        spatial_fallback: int = 640,
    ) -> BenchmarkResult:
        if runs < 1:
            raise ValueError(f"runs must be >= 1, got {runs}")
        if warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {warmup}")

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        sess_opts = ort.SessionOptions()
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if intra_op_num_threads is not None and intra_op_num_threads > 0:
            sess_opts.intra_op_num_threads = intra_op_num_threads
        if inter_op_num_threads is not None and inter_op_num_threads > 0:
            sess_opts.inter_op_num_threads = inter_op_num_threads

        sess = ort.InferenceSession(
            str(path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )

        feed: dict[str, np.ndarray] = {}
        rng = np.random.default_rng(123)
        for inp in sess.get_inputs():
            raw_shape = inp.shape or [1, 3, spatial_fallback, spatial_fallback]
            shape = [
                d
                if isinstance(d, int) and d > 0
                else (1 if idx == 0 else spatial_fallback)
                for idx, d in enumerate(raw_shape)
            ]
            feed[inp.name] = _make_dummy_input(inp.type, shape, rng)

        out_names = [o.name for o in sess.get_outputs()]
        for _ in range(warmup):
            sess.run(out_names, feed)

        gc.collect()
        latencies_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(out_names, feed)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(latencies_ms, dtype=np.float64)
        q25, p50, q75, p95, p99 = np.percentile(arr, [25, 50, 75, 95, 99])
        return BenchmarkResult(
            target=self.name,
            precision_mode=precision_mode,
            p50_ms=round(float(p50), 3),
            p99_ms=round(float(p99), 3),
            artifact_mb=round(path.stat().st_size / (1024 * 1024), 3),
            artifact_path=str(path.resolve()),
            min_ms=round(float(np.min(arr)), 3),
            mean_ms=round(float(np.mean(arr)), 3),
            std_ms=round(float(np.std(arr)), 3),
            p95_ms=round(float(p95), 3),
            iqr_ms=round(float(q75 - q25), 3),
            runs=runs,
            warmup=warmup,
            ort_version=ort.__version__,
            cpu_count=os.cpu_count() or 0,
            intra_op_threads=intra_op_num_threads if (intra_op_num_threads or 0) > 0 else None,
            inter_op_threads=inter_op_num_threads if (inter_op_num_threads or 0) > 0 else None,
        )

