from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from qaas.backends.base import BenchmarkResult


def write_diff_report(
    out_dir: str | Path,
    graph_info: dict[str, Any],
    fp32_bench: BenchmarkResult,
    int8_bench: BenchmarkResult,
    mixed_bench: BenchmarkResult,
    policy: dict[str, Any],
) -> tuple[Path, Path]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    payload = {
        "graph": graph_info,
        "benchmarks": {
            "fp32": asdict(fp32_bench),
            "int8_ptq": asdict(int8_bench),
            "mixed_precision": asdict(mixed_bench),
        },
        "policy": policy,
    }
    json_path = root / "report.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if "dynamic_inputs" in graph_info:
        dynamic_count = len(graph_info["dynamic_inputs"])
    else:
        dynamic_count = sum(
            1 for inp in graph_info.get("inputs", []) if inp.get("dynamic")
        )
    risky_ops = graph_info.get("risky_ops", [])

    md_lines = [
        "# Quantization & Latency Diff Report",
        "",
        f"- **Model:** `{graph_info['model_path']}`",
        f"- **Nodes / Weights:** {graph_info['num_nodes']} nodes / {graph_info['weight_mb']} MB",
        f"- **Dynamic Inputs:** {dynamic_count} | **Risky Ops:** {', '.join(risky_ops) or 'None'}",
        "",
        "| Variant | p50 (ms) | p99 (ms) | Size (MB) |",
        "|---|---:|---:|---:|",
        f"| FP32 | {fp32_bench.p50_ms} | {fp32_bench.p99_ms} | {fp32_bench.artifact_mb} |",
        f"| INT8 PTQ | {int8_bench.p50_ms} | {int8_bench.p99_ms} | {int8_bench.artifact_mb} |",
        f"| Mixed Precision | {mixed_bench.p50_ms} | {mixed_bench.p99_ms} | {mixed_bench.artifact_mb} |",
        "",
        f"## Excluded Nodes ({len(policy['excluded_nodes'])})",
        "",
    ]
    for node in policy["excluded_nodes"]:
        md_lines.append(f"- `{node}`")

    md_path = root / "report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, md_path

