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
    *,
    diagnostics: dict[str, Any] | None = None,
    calibration_meta: dict[str, Any] | None = None,
    output_drift_comparison: dict[str, Any] | None = None,
    runtime_meta: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "schema_version": "0.2",
        "graph": graph_info,
        "benchmarks": {
            "fp32": asdict(fp32_bench),
            "int8_ptq": asdict(int8_bench),
            "mixed_precision": asdict(mixed_bench),
        },
        "policy": policy,
    }
    if diagnostics is not None:
        payload["sensitivity_diagnostics_summary"] = {
            "topology": diagnostics.get("topology", {}),
            "summary": diagnostics.get("summary", {}),
        }
    if calibration_meta is not None:
        payload["calibration"] = calibration_meta
    if output_drift_comparison is not None:
        payload["output_drift_comparison"] = output_drift_comparison
    if runtime_meta is not None:
        payload["runtime"] = runtime_meta

    json_path = root / "report.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if "dynamic_inputs" in graph_info:
        dynamic_count = len(graph_info["dynamic_inputs"])
    else:
        dynamic_count = sum(
            1 for inp in graph_info.get("inputs", []) if inp.get("dynamic")
        )
    risky_ops = graph_info.get("risky_ops", [])

    def _fmt_opt(val: float | None) -> str:
        return "-" if val is None else str(val)

    md_lines = [
        "# Quantization & Latency Diff Report",
        "",
        f"- **Model:** `{graph_info.get('model_path', 'unknown')}`",
        f"- **Nodes / Weights:** {graph_info.get('num_nodes', '?')} nodes / {graph_info.get('weight_mb', '?')} MB",
        f"- **Dynamic Inputs:** {dynamic_count} | **Risky Ops:** {', '.join(risky_ops) or 'None'}",
    ]
    if calibration_meta:
        md_lines.append(
            f"- **Calibration:** `{calibration_meta.get('calibration_source', 'unknown')}` "
            f"({calibration_meta.get('sample_count', '?')} samples, `{calibration_meta.get('preprocessing', 'unknown')}`)"
        )
    if runtime_meta:
        md_lines.append(
            f"- **Runtime:** Python `{runtime_meta.get('python_version', '?')}` | "
            f"ORT `{runtime_meta.get('ort_version', '?')}` | ONNX `{runtime_meta.get('onnx_version', '?')}` | "
            f"CPUs `{runtime_meta.get('cpu_count', '?')}` | Threads `{runtime_meta.get('intra_op_threads', 'auto')}`"
        )

    md_lines.extend(
        [
            "",
            "| Variant | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | mean (ms) | std (ms) | Size (MB) | Runs |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| FP32 | {fp32_bench.p50_ms} | {_fmt_opt(fp32_bench.p95_ms)} | {fp32_bench.p99_ms} | {_fmt_opt(fp32_bench.min_ms)} | {_fmt_opt(fp32_bench.mean_ms)} | {_fmt_opt(fp32_bench.std_ms)} | {fp32_bench.artifact_mb} | {fp32_bench.runs} |",
            f"| INT8 PTQ | {int8_bench.p50_ms} | {_fmt_opt(int8_bench.p95_ms)} | {int8_bench.p99_ms} | {_fmt_opt(int8_bench.min_ms)} | {_fmt_opt(int8_bench.mean_ms)} | {_fmt_opt(int8_bench.std_ms)} | {int8_bench.artifact_mb} | {int8_bench.runs} |",
            f"| Mixed Precision | {mixed_bench.p50_ms} | {_fmt_opt(mixed_bench.p95_ms)} | {mixed_bench.p99_ms} | {_fmt_opt(mixed_bench.min_ms)} | {_fmt_opt(mixed_bench.mean_ms)} | {_fmt_opt(mixed_bench.std_ms)} | {mixed_bench.artifact_mb} | {mixed_bench.runs} |",
        ]
    )

    if diagnostics:
        summary = diagnostics.get("summary", {})
        topo = diagnostics.get("topology", {})
        fp32_lin = topo.get("fp32", {}).get("is_linear_chain")
        q_lin = topo.get("quant_stripped", {}).get("is_linear_chain")
        md_lines.extend(
            [
                "",
                "## Sensitivity Diagnostics Summary",
                "",
                f"- **Linear Chain (FP32 / Quant-stripped):** `{fp32_lin}` / `{q_lin}`",
                f"- **Matched / Scored:** {summary.get('matched_pairs', 0)} / {summary.get('scored_tensors', 0)}",
                f"- **Unmapped (FP32 / Quant):** {summary.get('unmapped_fp32_count', 0)} / {summary.get('unmapped_quant_count', 0)}",
                f"- **Skipped / Partial-Batch Issues:** {summary.get('skipped_pair_count', 0)} / {summary.get('partial_batch_issue_count', 0)}",
                f"- **Positional Fallback (used / blocked):** `{summary.get('positional_fallback_used', False)}` / `{summary.get('positional_fallback_blocked', False)}`",
            ]
        )

    if output_drift_comparison:
        int8_outs = output_drift_comparison.get("int8_ptq", {}).get("outputs", {})
        mixed_outs = output_drift_comparison.get("mixed_precision", {}).get("outputs", {})
        shared_outs = sorted(set(int8_outs) | set(mixed_outs))
        if shared_outs:
            md_lines.extend(
                [
                    "",
                    "## End-to-End Output Drift (FP32 Reference)",
                    "",
                    "| Output | INT8 Drift | Mixed Drift | INT8 MSE | Mixed MSE | INT8 NMSE | Mixed NMSE | INT8 SQNR (dB) | Mixed SQNR (dB) |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for out_name in shared_outs:
                i_row = int8_outs.get(out_name, {})
                m_row = mixed_outs.get(out_name, {})
                md_lines.append(
                    f"| `{out_name}` | {i_row.get('cosine_drift', '-')} | {m_row.get('cosine_drift', '-')} | "
                    f"{i_row.get('mse', '-')} | {m_row.get('mse', '-')} | "
                    f"{i_row.get('nmse', '-')} | {m_row.get('nmse', '-')} | "
                    f"{i_row.get('sqnr_db', '-')} | {m_row.get('sqnr_db', '-')} |"
                )
                i_hb = i_row.get("head_breakdown")
                m_hb = m_row.get("head_breakdown")
                if i_hb or m_hb:
                    i_hb = i_hb or {}
                    m_hb = m_hb or {}
                    for part in ("box", "class"):
                        ip = i_hb.get(part, {})
                        mp = m_hb.get(part, {})
                        md_lines.append(
                            f"| `{out_name} [{part}]` | {ip.get('cosine_drift', '-')} | {mp.get('cosine_drift', '-')} | "
                            f"{ip.get('mse', '-')} | {mp.get('mse', '-')} | "
                            f"{ip.get('nmse', '-')} | {mp.get('nmse', '-')} | "
                            f"{ip.get('sqnr_db', '-')} | {mp.get('sqnr_db', '-')} |"
                        )

    excluded_nodes = policy.get("excluded_nodes", [])
    top_rows = policy.get("top_sensitive_tensors", [])
    md_lines.extend(
        [
            "",
            f"## Excluded Nodes ({len(excluded_nodes)})",
            "",
        ]
    )
    if policy.get("exclusion_strategy"):
        md_lines.append(f"- **Strategy:** `{policy['exclusion_strategy']}`")
        md_lines.append("")
    for node in excluded_nodes:
        md_lines.append(f"- `{node}`")

    if top_rows:
        md_lines.extend(
            [
                "",
                "## Top Sensitive Tensors",
                "",
                "| Tensor | Match | Producer | Quant Producer | Cosine Drift | MSE | NMSE | SQNR (dB) |",
                "|---|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for row in top_rows:
            md_lines.append(
                f"| `{row.get('tensor', '')}` | `{row.get('match_source', '-')}` | "
                f"`{row.get('producer_node', '-')}` | `{row.get('quant_producer_node', '-')}` | "
                f"{row.get('cosine_drift', '-')} | {row.get('mse', '-')} | "
                f"{row.get('nmse', '-')} | {row.get('sqnr_db', '-')} |"
            )

    md_path = root / "report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, md_path

