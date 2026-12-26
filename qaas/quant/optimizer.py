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
from qaas.quant.policy import (
    build_mixed_precision_policy,
    build_semantic_candidate_groups,
    detect_weight_bias_outliers,
    detect_yolo_head_tail_nodes,
    save_policy,
)
from qaas.quant.sensitivity import (
    _output_composite_score,
    analyze_layer_sensitivity,
    compute_output_drift,
    score_marginal_sensitivity,
)
from qaas.quant.streaming_calib import compute_streaming_percentile_cache

DEFAULT_PTQ_RECIPES: tuple[dict[str, Any], ...] = (
    {
        "name": "a8w8_minmax_per_tensor",
        "method": CalibrationMethod.MinMax,
        "per_channel": False,
        "exclude_head_tail": False,
        "activation_type": QuantType.QUInt8,
        "weight_type": QuantType.QInt8,
    },
    {
        "name": "a8w8_minmax_per_tensor_head_fp32",
        "method": CalibrationMethod.MinMax,
        "per_channel": False,
        "exclude_head_tail": True,
        "activation_type": QuantType.QUInt8,
        "weight_type": QuantType.QInt8,
    },
    {
        "name": "a8w8_minmax_per_channel",
        "method": CalibrationMethod.MinMax,
        "per_channel": True,
        "exclude_head_tail": False,
        "activation_type": QuantType.QUInt8,
        "weight_type": QuantType.QInt8,
    },
    {
        "name": "a8w8_minmax_per_channel_head_fp32",
        "method": CalibrationMethod.MinMax,
        "per_channel": True,
        "exclude_head_tail": True,
        "activation_type": QuantType.QUInt8,
        "weight_type": QuantType.QInt8,
    },
    {
        "name": "a8w8_sym_minmax_per_channel_head_fp32",
        "method": CalibrationMethod.MinMax,
        "per_channel": True,
        "exclude_head_tail": True,
        "activation_type": QuantType.QInt8,
        "weight_type": QuantType.QInt8,
    },
)

A16W8_PTQ_RECIPES: tuple[dict[str, Any], ...] = (
    {
        "name": "a16w8_minmax_per_channel_head_fp32",
        "method": CalibrationMethod.MinMax,
        "per_channel": True,
        "exclude_head_tail": True,
        "activation_type": QuantType.QUInt16,
        "weight_type": QuantType.QInt8,
    },
)

STREAMING_PERCENTILE_RECIPES: tuple[dict[str, Any], ...] = (
    {
        "name": "a8w8_p999_per_channel_head_fp32",
        "method": CalibrationMethod.MinMax,
        "per_channel": True,
        "exclude_head_tail": True,
        "activation_type": QuantType.QUInt8,
        "weight_type": QuantType.QInt8,
        "streaming_percentile": 99.9,
    },
    {
        "name": "a8w8_p9999_safe_per_channel_head_fp32",
        "method": CalibrationMethod.MinMax,
        "per_channel": True,
        "exclude_head_tail": True,
        "activation_type": QuantType.QUInt8,
        "weight_type": QuantType.QInt8,
        "streaming_percentile": 99.99,
        "streaming_num_bins": 4096,
        "streaming_unclipped_substrings": ("cv3", "Softmax", "/attn/"),
    },
    {
        "name": "a16w8_p999_per_channel_head_fp32",
        "method": CalibrationMethod.MinMax,
        "per_channel": True,
        "exclude_head_tail": True,
        "activation_type": QuantType.QUInt16,
        "weight_type": QuantType.QInt8,
        "streaming_percentile": 99.9,
    },
)

HISTOGRAM_PTQ_RECIPES: tuple[dict[str, Any], ...] = (
    {
        "name": "entropy_per_channel",
        "method": CalibrationMethod.Entropy,
        "per_channel": True,
        "exclude_head_tail": False,
        "activation_type": QuantType.QUInt8,
        "weight_type": QuantType.QInt8,
    },
    {
        "name": "percentile_per_channel",
        "method": CalibrationMethod.Percentile,
        "per_channel": True,
        "exclude_head_tail": False,
        "activation_type": QuantType.QUInt8,
        "weight_type": QuantType.QInt8,
    },
)


def _method_label(method: Any) -> str:
    return getattr(method, "name", str(method))


def _quant_type_label(qt: Any) -> str:
    return getattr(qt, "name", str(qt))


def _extract_head_sqnr(drift: dict[str, Any]) -> tuple[float | None, float | None]:
    outs = drift.get("outputs", {})
    for entry in outs.values():
        hb = entry.get("head_breakdown")
        if hb:
            return hb.get("box", {}).get("sqnr_db"), hb.get("class", {}).get("sqnr_db")
    return None, None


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
    patience: int = 3,
    block_grouping: bool = True,
    fp32_model: onnx.ModelProto | None = None,
) -> dict[str, Any]:
    """Sweeps PTQ recipes then runs a greedy marginal/block mixed-precision loop with patience & revert."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / "_opt_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        loaded_fp32 = fp32_model if fp32_model is not None else onnx.load(str(fp32_model_path))
        head_tail = detect_yolo_head_tail_nodes(fp32_model_path, fp32_model=loaded_fp32)
        outliers = detect_weight_bias_outliers(fp32_model_path, fp32_model=loaded_fp32)
        real_names = {n.name for n in loaded_fp32.graph.node if n.name}

        # Precompute shared streaming percentile caches once per unique config.
        stream_cache_by_key: dict[tuple[float, int, tuple[str, ...]], Path] = {}
        for idx, recipe in enumerate(recipes):
            p = recipe.get("streaming_percentile")
            if p is not None:
                p_val = float(p)
                n_bins = int(recipe.get("streaming_num_bins", 2048))
                unclip = tuple(recipe.get("streaming_unclipped_substrings", ()))
                s_key = (p_val, n_bins, unclip)
                if s_key not in stream_cache_by_key:
                    c_path = tmp_dir / f"stream_p{str(p_val).replace('.', '_')}_{idx}.cache"
                    compute_streaming_percentile_cache(
                        fp32_model_path,
                        batches,
                        c_path,
                        percentile=p_val,
                        num_bins=n_bins,
                        unclipped_substrings=unclip or None,
                        fp32_model=loaded_fp32,
                        work_dir=tmp_dir,
                    )
                    stream_cache_by_key[s_key] = c_path

        sweep_entries: list[dict[str, Any]] = []
        best_ptq: dict[str, Any] | None = None
        best_ptq_key = (float("inf"), float("inf"))

        # Stage 1: Outer PTQ recipe sweep (caching calibration ranges per recipe).
        for recipe in recipes:
            r_name = recipe["name"]
            method = recipe["method"]
            per_channel = bool(recipe.get("per_channel", False))
            excl_head = bool(recipe.get("exclude_head_tail", False))
            act_type = recipe.get("activation_type", QuantType.QUInt8)
            wt_type = recipe.get("weight_type", QuantType.QInt8)
            stream_p = recipe.get("streaming_percentile")
            stream_bins = int(recipe.get("streaming_num_bins", 2048))
            stream_unclip = tuple(recipe.get("streaming_unclipped_substrings", ()))
            base_excl = head_tail if excl_head else []

            if stream_p is not None:
                cache_path = stream_cache_by_key[(float(stream_p), stream_bins, stream_unclip)]
                calib_label = (
                    f"streaming_p{stream_p}_safe" if stream_unclip else f"streaming_p{stream_p}"
                )
            else:
                cache_path = tmp_dir / f"{r_name}.cache"
                calib_label = _method_label(method)
            model_path = tmp_dir / f"{r_name}.onnx"
            try:
                quantize_static(
                    model_input=str(fp32_model_path),
                    model_output=str(model_path),
                    calibration_data_reader=DictCalibrationDataReader(batches),
                    quant_format=QuantFormat.QDQ,
                    activation_type=act_type,
                    weight_type=wt_type,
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
                        "method": calib_label,
                        "activation_type": _quant_type_label(act_type),
                        "weight_type": _quant_type_label(wt_type),
                        "per_channel": per_channel,
                        "exclude_head_tail": excl_head,
                    }
                )
                continue

            drift = compute_output_drift(
                fp32_model_path, model_path, batches, max_probe_batches=max_probe_batches
            )
            comp, mse = _output_composite_score(drift)
            box_sqnr, cls_sqnr = _extract_head_sqnr(drift)
            size_mb = round(model_path.stat().st_size / (1024 * 1024), 3)
            entry = {
                "name": r_name,
                "status": "ok",
                "method": calib_label,
                "activation_type": _quant_type_label(act_type),
                "weight_type": _quant_type_label(wt_type),
                "per_channel": per_channel,
                "exclude_head_tail": excl_head,
                "base_excluded_nodes": list(base_excl),
                "composite_score": round(comp, 6),
                "output_mse": round(mse, 6),
                "box_sqnr_db": box_sqnr,
                "class_sqnr_db": cls_sqnr,
                "outputs": drift.get("outputs", {}),
                "size_mb": size_mb,
            }
            sweep_entries.append(entry)
            if (comp, mse) < best_ptq_key:
                best_ptq_key = (comp, mse)
                best_ptq = {
                    **entry,
                    "method_obj": method,
                    "act_type_obj": act_type,
                    "wt_type_obj": wt_type,
                    "cache_path": cache_path,
                    "model_path": model_path,
                }
            gc.collect()

        if best_ptq is None:
            raise RuntimeError("All PTQ sweep recipes failed; see sweep_entries for errors.")

        # Stage 2: Cumulative sensitivity to pick candidate nodes / semantic blocks.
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

        base_excl_nodes: list[str] = list(best_ptq["base_excluded_nodes"])
        if block_grouping:
            candidate_groups = build_semantic_candidate_groups(
                fp32_model_path,
                sens_rows,
                fp32_model=loaded_fp32,
                base_excluded_nodes=base_excl_nodes,
                outlier_nodes=outliers,
                ranking_metric=ranking_metric,
                max_groups=max(candidate_pool, 0),
            )
            candidates = [g["name"] for g in candidate_groups]
        else:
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
            single_nodes = [
                n for n in pool_policy["excluded_nodes"] if n in real_names and n not in base_excl_nodes
            ]
            candidate_groups = [{"name": n, "nodes": [n], "source": "single_node"} for n in single_nodes]
            candidates = list(single_nodes)

        # Stage 3: Greedy loop with patience & revert-on-regression.
        current_excl = list(base_excl_nodes)
        current_comp, current_mse = best_ptq_key
        current_drift = {"outputs": best_ptq["outputs"]}
        current_model = out_root / "model_best.onnx"
        shutil.copy2(best_ptq["model_path"], current_model)

        iterations: list[dict[str, Any]] = []
        stop_reason = "max_exclude_reached"
        remaining_groups = list(candidate_groups)
        accepted_steps = 0
        consecutive_rejects = 0
        eff_patience = max(1, patience)

        if max_exclude <= 0 or not remaining_groups:
            stop_reason = "no_candidates" if not remaining_groups else "max_exclude_zero"
        elif current_comp <= target_composite:
            stop_reason = "target_composite_reached"
        else:
            step = 0
            while remaining_groups and accepted_steps < max_exclude:
                step += 1
                # Score remaining groups against current baseline using cached calibration ranges.
                if block_grouping:
                    scored_groups: list[tuple[float, float, dict[str, Any], Path]] = []
                    for g_idx, grp in enumerate(remaining_groups):
                        trial_nodes = list(dict.fromkeys(current_excl + grp["nodes"]))
                        trial_p = tmp_dir / f"s{step}_g{g_idx}.onnx"
                        try:
                            quantize_static(
                                model_input=str(fp32_model_path),
                                model_output=str(trial_p),
                                calibration_data_reader=DictCalibrationDataReader(batches),
                                quant_format=QuantFormat.QDQ,
                                activation_type=best_ptq["act_type_obj"],
                                weight_type=best_ptq["wt_type_obj"],
                                per_channel=best_ptq["per_channel"],
                                calibrate_method=best_ptq["method_obj"],
                                calibration_cache_path=str(best_ptq["cache_path"]),
                                nodes_to_exclude=trial_nodes,
                            )
                            td = compute_output_drift(
                                fp32_model_path,
                                trial_p,
                                batches,
                                max_probe_batches=min(max_probe_batches, 4),
                            )
                            tc, tm = _output_composite_score(td)
                            scored_groups.append((current_comp - tc, current_mse - tm, grp, trial_p))
                        except Exception:
                            trial_p.unlink(missing_ok=True)
                    if not scored_groups:
                        stop_reason = "no_marginal_results"
                        break
                    scored_groups.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    _, _, top_grp, top_trial_path = scored_groups[0]
                    for _, _, _, tp in scored_groups[1:]:
                        tp.unlink(missing_ok=True)
                    trial_excl = list(dict.fromkeys(current_excl + top_grp["nodes"]))
                    trial_path = top_trial_path
                    cand_label = top_grp["name"]
                    remaining_groups = [g for g in remaining_groups if g["name"] != cand_label]
                else:
                    marginal = score_marginal_sensitivity(
                        fp32_model_path,
                        [g["nodes"][0] for g in remaining_groups],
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
                    cand_label = marginal[0]["node"]
                    remaining_groups = [g for g in remaining_groups if g["name"] != cand_label]
                    trial_excl = list(dict.fromkeys(current_excl + [cand_label]))
                    trial_path = tmp_dir / f"iter_{step}.onnx"
                    quantize_static(
                        model_input=str(fp32_model_path),
                        model_output=str(trial_path),
                        calibration_data_reader=DictCalibrationDataReader(batches),
                        quant_format=QuantFormat.QDQ,
                        activation_type=best_ptq["act_type_obj"],
                        weight_type=best_ptq["wt_type_obj"],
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
                    trial_path.unlink(missing_ok=True)
                    prev_comp = current_comp
                    current_excl = trial_excl
                    current_comp = trial_comp
                    current_mse = trial_mse
                    current_drift = trial_drift
                    accepted_steps += 1
                    consecutive_rejects = 0
                    box_sq, cls_sq = _extract_head_sqnr(trial_drift)
                    iterations.append(
                        {
                            "step": step,
                            "node": cand_label,
                            "num_nodes_added": len(trial_excl) - len(base_excl_nodes),
                            "action": "accepted",
                            "prev_composite": round(prev_comp, 6),
                            "new_composite": round(trial_comp, 6),
                            "improvement": round(improvement, 6),
                            "new_mse": round(trial_mse, 6),
                            "box_sqnr_db": box_sq,
                            "class_sqnr_db": cls_sq,
                            "size_mb": round(current_model.stat().st_size / (1024 * 1024), 3),
                        }
                    )
                    if current_comp <= target_composite:
                        stop_reason = "target_composite_reached"
                        break
                else:
                    trial_path.unlink(missing_ok=True)
                    consecutive_rejects += 1
                    iterations.append(
                        {
                            "step": step,
                            "node": cand_label,
                            "action": "reverted",
                            "prev_composite": round(current_comp, 6),
                            "trial_composite": round(trial_comp, 6),
                            "improvement": round(improvement, 6),
                            "trial_mse": round(trial_mse, 6),
                        }
                    )
                    if consecutive_rejects >= eff_patience:
                        stop_reason = "patience_exhausted"
                        break
                gc.collect()
            else:
                stop_reason = (
                    "max_exclude_reached" if accepted_steps >= max_exclude else "candidates_exhausted"
                )

        final_box_sqnr, final_cls_sqnr = _extract_head_sqnr(current_drift)
        best_policy = {
            "policy_version": "0.3",
            "quant_format": "QDQ",
            "activation_type": best_ptq["activation_type"],
            "weight_type": best_ptq["weight_type"],
            "winning_recipe": best_ptq["name"],
            "calibrate_method": best_ptq["method"],
            "per_channel": best_ptq["per_channel"],
            "exclude_head_tail": best_ptq["exclude_head_tail"],
            "block_grouping": block_grouping,
            "patience": eff_patience,
            "ranking_metric": ranking_metric,
            "excluded_nodes": current_excl,
            "head_tail_detected": head_tail,
            "weight_bias_outliers": outliers,
            "stop_reason": stop_reason,
            "final_composite_score": round(current_comp, 6),
            "final_output_mse": round(current_mse, 6),
            "final_box_sqnr_db": final_box_sqnr,
            "final_class_sqnr_db": final_cls_sqnr,
            "final_outputs": current_drift.get("outputs", {}),
        }
        save_policy(best_policy, out_root / "policy_best.json")

        payload = {
            "model": str(fp32_model_path),
            "winning_ptq_recipe": {
                k: v
                for k, v in best_ptq.items()
                if k not in {"method_obj", "act_type_obj", "wt_type_obj", "cache_path", "model_path"}
            },
            "weight_bias_outliers": outliers,
            "sweep_results": sweep_entries,
            "candidate_pool": candidates,
            "candidate_groups": candidate_groups,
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
            f"- **Winning PTQ Recipe:** `{best_ptq['name']}` (`{best_ptq['activation_type']}/{best_ptq['weight_type']}`, `{best_ptq['method']}`, `per_channel={best_ptq['per_channel']}`, `exclude_head_tail={best_ptq['exclude_head_tail']}`)",
            f"- **Ranking Metric (Stage 1):** `{ranking_metric}` | **Block Grouping:** `{block_grouping}` | **Patience:** `{eff_patience}` | **Stop Reason:** `{stop_reason}`",
            f"- **Best Model:** `{current_model.name}` ({payload['best_model_size_mb']} MB) | **Final Composite:** `{round(current_comp, 6)}` | **Final MSE:** `{round(current_mse, 6)}` | **Box/Class SQNR:** `{final_box_sqnr}` / `{final_cls_sqnr}` dB",
            "",
            "## Outer PTQ Recipe Sweep (Pareto Table)",
            "",
            "| Recipe | Act / Wt | Calib | Per-Ch | Head FP32 | Box SQNR (dB) | Class SQNR (dB) | Composite (↓) | Output MSE (↓) | Size (MB) | Status |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for s in sweep_entries:
            if s["status"] == "ok":
                md_lines.append(
                    f"| `{s['name']}` | `{s['activation_type']}/{s['weight_type']}` | `{s['method']}` | `{s['per_channel']}` | `{s['exclude_head_tail']}` | "
                    f"{s.get('box_sqnr_db', '-')} | {s.get('class_sqnr_db', '-')} | {s['composite_score']} | {s['output_mse']} | {s['size_mb']} | ok |"
                )
            else:
                md_lines.append(
                    f"| `{s['name']}` | `{s.get('activation_type', '-')}/{s.get('weight_type', '-')}` | `{s['method']}` | `{s['per_channel']}` | `{s['exclude_head_tail']}` | - | - | - | - | - | error: {s.get('error', '')[:60]} |"
                )

        if outliers:
            md_lines.extend(
                [
                    "",
                    "## Weight / Bias Scale Outliers Detected",
                    "",
                    "| Node | Op | Bias/Scale Ratio | Channel Range Ratio |",
                    "|---|---|---:|---:|",
                ]
            )
            for o in outliers[:10]:
                md_lines.append(
                    f"| `{o['node']}` | `{o['op_type']}` | {o['bias_scale_ratio']} | {o['channel_range_ratio']} |"
                )

        md_lines.extend(["", "## Inner Greedy Marginal Loop", ""])
        if iterations:
            md_lines.extend(
                [
                    "| Step | Candidate | Action | Prev Composite | New/Trial Composite | Δ Improvement |",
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

