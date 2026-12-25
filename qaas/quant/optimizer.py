from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

from qaas.quant.calib import DictCalibrationDataReader
from qaas.quant.policy import build_mixed_precision_policy, detect_yolo_head_tail_nodes, save_policy
from qaas.quant.sensitivity import (
    _output_composite_score,
    analyze_layer_sensitivity,
    compute_output_drift,
    score_marginal_sensitivity,
)

DEFAULT_PTQ_RECIPES: tuple[dict[str, Any], ...] = (
    {"name": "minmax_per_tensor", "method": CalibrationMethod.MinMax, "per_channel": False, "exclude_head_tail": False},
    {"name": "minmax_per_tensor_head_fp32", "method": CalibrationMethod.MinMax, "per_channel": False, "exclude_head_tail": True},
    {"name": "minmax_per_channel", "method": CalibrationMethod.MinMax, "per_channel": True, "exclude_head_tail": False},
    {"name": "minmax_per_channel_head_fp32", "method": CalibrationMethod.MinMax, "per_channel": True, "exclude_head_tail": True},
)

HISTOGRAM_PTQ_RECIPES: tuple[dict[str, Any], ...] = (
    {"name": "entropy_per_channel", "method": CalibrationMethod.Entropy, "per_channel": True, "exclude_head_tail": False},
    {"name": "percentile_per_channel", "method": CalibrationMethod.Percentile, "per_channel": True, "exclude_head_tail": False},
)


def _method_label(method: Any) -> str:
    return getattr(method, "name", str(method))


def optimize_qdq_model(
    fp32_model_path: str | Path,
    batches: list[dict[str, np.ndarray]],
    out_dir: str | Path,
    *,
    recipes: tuple[dict[str, Any], ...] | list[dict[str, Any]] = DEFAULT_PTQ_RECIPES,
    max_probe_batches: int = 8,
    candidate_pool: int = 10,
    max_exclude: int = 5,
    min_improvement: float = 1e-5,
    target_composite: float = 0.0,
    exclude_op_types: set[str] | None = None,
    ranking_metric: str = "nmse",
    output_chunk_size: int = 0,
    fp32_model: onnx.ModelProto | None = None,
) -> dict[str, Any]:
    """Sweeps PTQ recipes then runs a greedy marginal mixed-precision loop with revert-on-regression."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / "_opt_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        loaded_fp32 = fp32_model if fp32_model is not None else onnx.load(str(fp32_model_path))
        head_tail = detect_yolo_head_tail_nodes(fp32_model_path, fp32_model=loaded_fp32)
        real_names = {n.name for n in loaded_fp32.graph.node if n.name}
        sweep_entries: list[dict[str, Any]] = []
        best_ptq: dict[str, Any] | None = None
        best_ptq_key = (float("inf"), float("inf"))

        # Stage 1: Outer PTQ recipe sweep (caching calibration ranges per recipe).
        for recipe in recipes:
            r_name = recipe["name"]
            method = recipe["method"]
            per_channel = bool(recipe.get("per_channel", False))
            excl_head = bool(recipe.get("exclude_head_tail", False))
            base_excl = head_tail if excl_head else []

            cache_path = tmp_dir / f"{r_name}.cache"
            model_path = tmp_dir / f"{r_name}.onnx"
            try:
                quantize_static(
                    model_input=str(fp32_model_path),
                    model_output=str(model_path),
                    calibration_data_reader=DictCalibrationDataReader(batches),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=per_channel,
                    calibrate_method=method,
                    calibration_cache_path=str(cache_path),
                    nodes_to_exclude=base_excl,
                )
            except Exception as exc:
                sweep_entries.append(
                    {
                        "name": r_name,
                        "status": "error",
                        "error": str(exc),
                        "method": _method_label(method),
                        "per_channel": per_channel,
                        "exclude_head_tail": excl_head,
                    }
                )
                continue

            drift = compute_output_drift(
                fp32_model_path, model_path, batches, max_probe_batches=max_probe_batches
            )
            comp, mse = _output_composite_score(drift)
            size_mb = round(model_path.stat().st_size / (1024 * 1024), 3)
            entry = {
                "name": r_name,
                "status": "ok",
                "method": _method_label(method),
                "per_channel": per_channel,
                "exclude_head_tail": excl_head,
                "base_excluded_nodes": list(base_excl),
                "composite_score": round(comp, 6),
                "output_mse": round(mse, 6),
                "outputs": drift.get("outputs", {}),
                "size_mb": size_mb,
            }
            sweep_entries.append(entry)
            if (comp, mse) < best_ptq_key:
                best_ptq_key = (comp, mse)
                best_ptq = {
                    **entry,
                    "method_obj": method,
                    "cache_path": cache_path,
                    "model_path": model_path,
                }
            gc.collect()

        if best_ptq is None:
            raise RuntimeError("All PTQ sweep recipes failed; see sweep_entries for errors.")

        # Stage 2: Cumulative sensitivity to pick a compact candidate pool.
        sens_rows, diagnostics = analyze_layer_sensitivity(
            fp32_model_path,
            best_ptq["model_path"],
            batches,
            out_root,
            max_probe_batches=max_probe_batches,
            ranking_metric=ranking_metric,
            output_chunk_size=output_chunk_size,
            fp32_model=loaded_fp32,
        )
        (out_root / "sensitivity_rows.json").write_text(
            json.dumps(sens_rows, indent=2), encoding="utf-8"
        )
        (out_root / "sensitivity_diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2), encoding="utf-8"
        )

        # Resolve candidate node list from top ranked rows (preferring quant_producer_node).
        base_excl_nodes: list[str] = list(best_ptq["base_excluded_nodes"])
        pool_policy = build_mixed_precision_policy(
            fp32_model_path,
            sens_rows,
            top_k_exclude=max(candidate_pool, 0),
            prefer_quant_producer=True,
            exclude_op_types=exclude_op_types,
            ranking_metric=ranking_metric,
            extra_excluded_nodes=base_excl_nodes,
            fp32_model=loaded_fp32,
        )
        candidates = [
            n
            for n in pool_policy["excluded_nodes"]
            if n in real_names and n not in base_excl_nodes
        ]

        # Stage 3: Greedy marginal mixed-precision loop with revert-on-regression.
        current_excl = list(base_excl_nodes)
        current_comp, current_mse = best_ptq_key
        current_drift = {"outputs": best_ptq["outputs"]}
        current_model = out_root / "model_best.onnx"
        shutil.copy2(best_ptq["model_path"], current_model)

        iterations: list[dict[str, Any]] = []
        stop_reason = "max_exclude_reached"
        remaining = list(candidates)

        if max_exclude <= 0 or not remaining:
            stop_reason = "no_candidates" if not remaining else "max_exclude_zero"
        elif current_comp <= target_composite:
            stop_reason = "target_composite_reached"
        else:
            for step in range(1, max_exclude + 1):
                if not remaining:
                    stop_reason = "candidates_exhausted"
                    break
                marginal = score_marginal_sensitivity(
                    fp32_model_path,
                    remaining,
                    batches,
                    out_root,
                    base_excluded_nodes=current_excl,
                    calibration_cache_path=best_ptq["cache_path"],
                    per_channel=best_ptq["per_channel"],
                    calibrate_method=best_ptq["method_obj"],
                    max_probe_batches=min(max_probe_batches, 4),
                )
                if not marginal:
                    stop_reason = "no_marginal_results"
                    break
                top = marginal[0]
                node = top["node"]
                remaining = [n for n in remaining if n != node]

                trial_path = tmp_dir / f"iter_{step}.onnx"
                trial_excl = current_excl + [node]
                quantize_static(
                    model_input=str(fp32_model_path),
                    model_output=str(trial_path),
                    calibration_data_reader=DictCalibrationDataReader(batches),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=best_ptq["per_channel"],
                    calibrate_method=best_ptq["method_obj"],
                    calibration_cache_path=str(best_ptq["cache_path"]),
                    nodes_to_exclude=trial_excl,
                )
                trial_drift = compute_output_drift(
                    fp32_model_path, trial_path, batches, max_probe_batches=max_probe_batches
                )
                trial_comp, trial_mse = _output_composite_score(trial_drift)
                improvement = current_comp - trial_comp

                if improvement >= min_improvement:
                    shutil.copy2(trial_path, current_model)
                    prev_comp = current_comp
                    current_excl = trial_excl
                    current_comp = trial_comp
                    current_mse = trial_mse
                    current_drift = trial_drift
                    iterations.append(
                        {
                            "step": step,
                            "node": node,
                            "action": "accepted",
                            "prev_composite": round(prev_comp, 6),
                            "new_composite": round(trial_comp, 6),
                            "improvement": round(improvement, 6),
                            "new_mse": round(trial_mse, 6),
                            "size_mb": round(trial_path.stat().st_size / (1024 * 1024), 3),
                        }
                    )
                    if current_comp <= target_composite:
                        stop_reason = "target_composite_reached"
                        break
                else:
                    iterations.append(
                        {
                            "step": step,
                            "node": node,
                            "action": "reverted",
                            "prev_composite": round(current_comp, 6),
                            "trial_composite": round(trial_comp, 6),
                            "improvement": round(improvement, 6),
                            "trial_mse": round(trial_mse, 6),
                        }
                    )
                    stop_reason = "no_further_improvement"
                    break

        best_policy = {
            "policy_version": "0.2",
            "quant_format": "QDQ",
            "activation_type": "QUInt8",
            "weight_type": "QInt8",
            "winning_recipe": best_ptq["name"],
            "calibrate_method": best_ptq["method"],
            "per_channel": best_ptq["per_channel"],
            "exclude_head_tail": best_ptq["exclude_head_tail"],
            "ranking_metric": ranking_metric,
            "excluded_nodes": current_excl,
            "head_tail_detected": head_tail,
            "stop_reason": stop_reason,
            "final_composite_score": round(current_comp, 6),
            "final_output_mse": round(current_mse, 6),
            "final_outputs": current_drift.get("outputs", {}),
        }
        save_policy(best_policy, out_root / "policy_best.json")

        payload = {
            "model": str(fp32_model_path),
            "winning_ptq_recipe": {k: v for k, v in best_ptq.items() if k not in {"method_obj", "cache_path", "model_path"}},
            "sweep_results": sweep_entries,
            "candidate_pool": candidates,
            "iterations": iterations,
            "stop_reason": stop_reason,
            "final_policy": best_policy,
            "best_model_path": str(current_model),
            "best_model_size_mb": round(current_model.stat().st_size / (1024 * 1024), 3),
        }
        (out_root / "sweep_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        md_lines = [
            "# QDQ Optimization Report",
            "",
            f"- **Model:** `{fp32_model_path}`",
            f"- **Winning PTQ Recipe:** `{best_ptq['name']}` (`{best_ptq['method']}`, `per_channel={best_ptq['per_channel']}`, `exclude_head_tail={best_ptq['exclude_head_tail']}`)",
            f"- **Ranking Metric (Stage 1):** `{ranking_metric}` | **Stop Reason:** `{stop_reason}`",
            f"- **Best Model:** `{current_model.name}` ({payload['best_model_size_mb']} MB) | **Final Composite:** `{round(current_comp, 6)}` | **Final MSE:** `{round(current_mse, 6)}`",
            "",
            "## Outer PTQ Recipe Sweep",
            "",
            "| Recipe | Method | Per-Ch | Head FP32 | Composite (↓) | Output MSE (↓) | Size (MB) | Status |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for s in sweep_entries:
            if s["status"] == "ok":
                md_lines.append(
                    f"| `{s['name']}` | `{s['method']}` | `{s['per_channel']}` | `{s['exclude_head_tail']}` | "
                    f"{s['composite_score']} | {s['output_mse']} | {s['size_mb']} | ok |"
                )
            else:
                md_lines.append(
                    f"| `{s['name']}` | `{s['method']}` | `{s['per_channel']}` | `{s['exclude_head_tail']}` | - | - | - | error: {s.get('error', '')[:60]} |"
                )

        md_lines.extend(["", "## Inner Greedy Marginal Loop", ""])
        if iterations:
            md_lines.extend(
                [
                    "| Step | Candidate Node | Action | Prev Composite | New/Trial Composite | Δ Improvement |",
                    "|---:|---|---|---:|---:|---:|",
                ]
            )
            for it in iterations:
                comp_after = it.get("new_composite", it.get("trial_composite"))
                md_lines.append(
                    f"| {it['step']} | `{it['node']}` | `{it['action']}` | {it['prev_composite']} | {comp_after} | {it['improvement']} |"
                )
        else:
            md_lines.append("_No greedy iterations executed._")

        md_lines.extend(["", f"## Final Excluded Nodes ({len(current_excl)})", ""])
        for n in current_excl:
            md_lines.append(f"- `{n}`")

        (out_root / "optimization_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        return payload
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
