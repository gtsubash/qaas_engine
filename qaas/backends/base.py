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


class TargetBackend(Protocol):
    name: str

    def benchmark(self, model_path: str, runs: int = 30, warmup: int = 5) -> BenchmarkResult: ...

