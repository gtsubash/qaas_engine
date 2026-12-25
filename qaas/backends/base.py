from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class BenchmarkResult:
    target: str
    precision_mode: str
    p50_ms: float
    p99_ms: float
    artifact_mb: float
    artifact_path: str
    notes: str = ""
    min_ms: float | None = None
    mean_ms: float | None = None
    std_ms: float | None = None
    p95_ms: float | None = None
    iqr_ms: float | None = None
    runs: int = 0
    warmup: int = 0
    ort_version: str = ""
    cpu_count: int = 0
    intra_op_threads: int | None = None
    inter_op_threads: int | None = None


class TargetBackend(Protocol):
    name: str

    def benchmark(
        self,
        model_path: str,
        runs: int = 100,
        warmup: int = 15,
        *,
        precision_mode: str = "FP32",
    ) -> BenchmarkResult: ...

