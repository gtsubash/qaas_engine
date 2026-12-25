from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from qaas.backends.base import BenchmarkResult


class OrtRunner:
    name = "ort-cpu"

    def benchmark(
        self,
        model_path: str,
        precision_mode: str = "FP32",
        runs: int = 30,
        warmup: int = 5,
    ) -> BenchmarkResult:
        path = Path(model_path)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

        feed: dict[str, np.ndarray] = {}
        rng = np.random.default_rng(123)
        for inp in sess.get_inputs():
            shape = [
                d if isinstance(d, int) and d > 0 else 1 for d in (inp.shape or [1, 3, 640, 640])
            ]
            if "float16" in inp.type:
                feed[inp.name] = rng.random(shape, dtype=np.float16)
            elif "uint8" in inp.type:
                feed[inp.name] = rng.integers(0, 255, size=shape, dtype=np.uint8)
            else:
                feed[inp.name] = rng.random(shape, dtype=np.float32)

        out_names = [o.name for o in sess.get_outputs()]
        for _ in range(warmup):
            sess.run(out_names, feed)

        latencies_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(out_names, feed)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(latencies_ms, dtype=np.float64)
        return BenchmarkResult(
            target=self.name,
            precision_mode=precision_mode,
            p50_ms=round(float(np.percentile(arr, 50)), 3),
            p99_ms=round(float(np.percentile(arr, 99)), 3),
            artifact_mb=round(path.stat().st_size / (1024 * 1024), 3),
            artifact_path=str(path.resolve()),
        )

