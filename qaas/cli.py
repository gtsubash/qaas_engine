from __future__ import annotations

import json
import logging
import os
import platform
from pathlib import Path

import onnx
import onnxruntime as ort
import typer
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from rich.console import Console
from rich.table import Table

from qaas.analyzer.graph_info import analyze_onnx
from qaas.backends.ort_runner import OrtRunner
from qaas.quant.calib import DictCalibrationDataReader, load_calib_batches_with_meta
from qaas.quant.optimizer import (
    A16W8_PTQ_RECIPES,
    DEFAULT_PTQ_RECIPES,
    HISTOGRAM_PTQ_RECIPES,
    STREAMING_PERCENTILE_RECIPES,
    optimize_qdq_model,
)
from qaas.quant.policy import build_mixed_precision_policy, detect_yolo_head_tail_nodes, save_policy
from qaas.quant.sensitivity import analyze_layer_sensitivity, compute_output_drift
from qaas.report.schema import write_diff_report

app = typer.Typer(help="QaaS Engine: ONNX graph analysis, sensitivity profiling, and diff reports.")
console = Console()

_CALIB_METHODS = {
    "minmax": CalibrationMethod.MinMax,
    "entropy": CalibrationMethod.Entropy,
    "percentile": CalibrationMethod.Percentile,
    "distribution": CalibrationMethod.Distribution,
}


def _resolve_input_shape(raw_dims: list[str], imgsz: int) -> tuple[int, ...]:
    if not raw_dims:
        return (1, 3, imgsz, imgsz)
    resolved: list[int] = []
    for idx, dim in enumerate(raw_dims):
        try:
            val = int(dim)
        except (TypeError, ValueError):
            val = 0
        if val > 0:
            resolved.append(val)
        else:
            resolved.append(1 if idx == 0 else imgsz)
    return tuple(resolved)


@app.command()
def analyze(model: Path = typer.Argument(..., exists=True)) -> None:
    """Inspect an ONNX graph for opsets, dynamic axes, weights, and risky ops."""
    info = analyze_onnx(model)
    console.print_json(data=info)


@app.command()
def run(
    model: Path = typer.Argument(..., exists=True, help="Input FP32 ONNX model"),
    calib_dir: Path = typer.Argument(..., help="Directory of calibration images"),
    out_dir: Path = typer.Option(Path("runs/latest"), help="Output artifact directory"),
    samples: int = typer.Option(32, min=1, help="Number of calibration samples"),
    top_k_exclude: int = typer.Option(10, min=0, help="Nodes to exclude in mixed-precision policy"),
    runs: int = typer.Option(100, min=1, help="Benchmark iterations per variant"),
    warmup: int = typer.Option(15, min=0, help="Warmup iterations per variant"),
    threads: int = typer.Option(
        min(4, os.cpu_count() or 1),
        min=0,
        help="ORT intra-op thread count (0 = ORT default; defaults to min(4, cpu_count) for WSL2 stability)",
    ),
    imgsz: int = typer.Option(640, min=1, help="Fallback spatial size for dynamic inputs"),
    per_channel: bool = typer.Option(False, help="Enable per-channel weight quantization"),
    calibrate_method: str = typer.Option(
        "MinMax", help="Calibration method: MinMax, Entropy, Percentile, Distribution"
    ),
    max_probe_batches: int = typer.Option(8, min=1, help="Max batches used for sensitivity scoring"),
    output_chunk_size: int = typer.Option(
        0, min=0, help="Score sensitivity outputs in chunks of N pairs (0 = single pass)"
    ),
    letterbox: bool = typer.Option(False, help="Use aspect-preserving YOLO letterbox preprocessing"),
    ranking_metric: str = typer.Option(
        "cosine", help="Sensitivity ranking metric: cosine, mse, nmse, sqnr"
    ),
    min_mse: float = typer.Option(0.0, min=0.0, help="Ignore rows below this MSE when excluding nodes"),
    exclude_op_types: str = typer.Option(
        "", help="Comma-separated op-type allowlist for exclusions (e.g. Conv,MatMul)"
    ),
    prefer_fp32_producer: bool = typer.Option(
        False, help="Exclude FP32 producer_node instead of QDQ-transparent quant_producer_node"
    ),
    exclude_head_tail: bool = typer.Option(
        False, help="Keep detected post-Conv decode tail nodes in FP32"
    ),
) -> None:
    """Run FP32 baseline, INT8 PTQ, sensitivity scoring, mixed-precision export, and diff report."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    calib_key = calibrate_method.strip().lower()
    if calib_key not in _CALIB_METHODS:
        raise typer.BadParameter(
            f"Unsupported calibrate_method '{calibrate_method}'. Choose from: MinMax, Entropy, Percentile, Distribution."
        )
    ort_calib_method = _CALIB_METHODS[calib_key]

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_model = onnx.load(str(model))
    info = analyze_onnx(model, model=fp32_model)
    inputs = info.get("inputs", [])
    if not inputs:
        raise typer.BadParameter(f"Model {model} declares no graph inputs.")
    if len(inputs) > 1:
        console.print(
            f"[yellow]Warning:[/yellow] Model declares {len(inputs)} inputs; calibration loads '{inputs[0]['name']}' only."
        )
    inp_meta = inputs[0]
    shape = _resolve_input_shape(inp_meta.get("shape", []), imgsz)
    batches, calib_meta = load_calib_batches_with_meta(
        calib_dir, inp_meta["name"], shape, max_samples=samples, letterbox=letterbox
    )
    if calib_meta["calibration_source"] == "synthetic":
        console.print(
            f"[yellow]Warning:[/yellow] Using {calib_meta['sample_count']} synthetic random frames "
            f"(no readable images found in {calib_dir})."
        )

    cache_path = out_dir / "calibration.cache"
    if cache_path.exists():
        cache_path.unlink()

    int8_path = out_dir / "model_int8.onnx"
    quantize_static(
        model_input=str(model),
        model_output=str(int8_path),
        calibration_data_reader=DictCalibrationDataReader(batches),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=ort_calib_method,
        calibration_cache_path=str(cache_path),
    )

    sensitivity, diagnostics = analyze_layer_sensitivity(
        model,
        int8_path,
        batches,
        out_dir,
        max_probe_batches=max_probe_batches,
        ranking_metric=ranking_metric,
        output_chunk_size=output_chunk_size,
        fp32_model=fp32_model,
    )
    (out_dir / "sensitivity_rows.json").write_text(
        json.dumps(sensitivity, indent=2), encoding="utf-8"
    )
    (out_dir / "sensitivity_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    op_filter = {s.strip() for s in exclude_op_types.split(",") if s.strip()} or None
    extra_excl = (
        detect_yolo_head_tail_nodes(model, fp32_model=fp32_model) if exclude_head_tail else None
    )
    policy = build_mixed_precision_policy(
        model,
        sensitivity,
        top_k_exclude=top_k_exclude,
        prefer_quant_producer=not prefer_fp32_producer,
        exclude_op_types=op_filter,
        ranking_metric=ranking_metric,
        min_mse=min_mse,
        extra_excluded_nodes=extra_excl,
        fp32_model=fp32_model,
    )
    save_policy(policy, out_dir / "policy.json")

    mixed_path = out_dir / "model_mixed.onnx"
    quantize_static(
        model_input=str(model),
        model_output=str(mixed_path),
        calibration_data_reader=DictCalibrationDataReader(batches),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=ort_calib_method,
        calibration_cache_path=str(cache_path),
        nodes_to_exclude=policy["excluded_nodes"],
    )

    output_drift_comparison = {
        "int8_ptq": compute_output_drift(
            model, int8_path, batches, max_probe_batches=max_probe_batches
        ),
        "mixed_precision": compute_output_drift(
            model, mixed_path, batches, max_probe_batches=max_probe_batches
        ),
    }

    intra_threads = threads if threads > 0 else None
    runner = OrtRunner()
    fp32_bench = runner.benchmark(
        str(model),
        runs=runs,
        warmup=warmup,
        precision_mode="FP32",
        intra_op_num_threads=intra_threads,
        spatial_fallback=imgsz,
    )
    int8_bench = runner.benchmark(
        str(int8_path),
        runs=runs,
        warmup=warmup,
        precision_mode="INT8_PTQ",
        intra_op_num_threads=intra_threads,
        spatial_fallback=imgsz,
    )
    mixed_bench = runner.benchmark(
        str(mixed_path),
        runs=runs,
        warmup=warmup,
        precision_mode="MIXED_QDQ",
        intra_op_num_threads=intra_threads,
        spatial_fallback=imgsz,
    )

    runtime_meta = {
        "python_version": platform.python_version(),
        "ort_version": ort.__version__,
        "onnx_version": onnx.__version__,
        "cpu_count": os.cpu_count() or 0,
        "intra_op_threads": intra_threads,
        "per_channel": per_channel,
        "calibrate_method": calibrate_method,
        "max_probe_batches": max_probe_batches,
        "runs": runs,
        "warmup": warmup,
    }

    json_path, md_path = write_diff_report(
        out_dir,
        info,
        fp32_bench,
        int8_bench,
        mixed_bench,
        policy,
        diagnostics=diagnostics,
        calibration_meta=calib_meta,
        output_drift_comparison=output_drift_comparison,
        runtime_meta=runtime_meta,
    )

    table = Table(title="QaaS Benchmark Summary")
    table.add_column("Variant")
    table.add_column("p50 (ms)", justify="right")
    table.add_column("p95 (ms)", justify="right")
    table.add_column("p99 (ms)", justify="right")
    table.add_column("Size (MB)", justify="right")
    for row in (fp32_bench, int8_bench, mixed_bench):
        table.add_row(
            row.precision_mode,
            str(row.p50_ms),
            str(row.p95_ms),
            str(row.p99_ms),
            str(row.artifact_mb),
        )
    console.print(table)
    console.print(f"Saved report: {md_path} and {json_path}")


@app.command()
def optimize(
    model: Path = typer.Argument(..., exists=True, help="Input FP32 ONNX model"),
    calib_dir: Path = typer.Argument(..., help="Directory of calibration images"),
    out_dir: Path = typer.Option(Path("runs/opt"), help="Output artifact directory"),
    samples: int = typer.Option(64, min=1, help="Number of calibration samples"),
    imgsz: int = typer.Option(640, min=1, help="Fallback spatial size for dynamic inputs"),
    letterbox: bool = typer.Option(True, help="Use aspect-preserving YOLO letterbox preprocessing"),
    max_probe_batches: int = typer.Option(8, min=1, help="Max batches used for drift scoring"),
    output_chunk_size: int = typer.Option(
        0, min=0, help="Score Stage-1 sensitivity outputs in chunks of N pairs (0 = single pass)"
    ),
    candidate_pool: int = typer.Option(10, min=0, help="Stage-1 candidate nodes for marginal scoring"),
    max_exclude: int = typer.Option(5, min=0, help="Max greedy marginal exclusions"),
    min_improvement: float = typer.Option(1e-5, min=0.0, help="Minimum composite drift improvement to accept"),
    target_composite: float = typer.Option(0.0, min=0.0, help="Early-stop composite drift target"),
    ranking_metric: str = typer.Option("nmse", help="Stage-1 metric: cosine, mse, nmse, sqnr"),
    exclude_op_types: str = typer.Option("", help="Comma-separated op-type allowlist for candidates"),
    include_histogram_methods: bool = typer.Option(
        False, help="Also sweep Entropy/Percentile (high RAM on 640x640; avoid on <=4GB WSL2 VMs)"
    ),
    include_a16w8: bool = typer.Option(
        True, help="Include A16W8 (QUInt16 act / QInt8 wt) PTQ recipes"
    ),
    include_streaming_percentile: bool = typer.Option(
        True, help="Include constant-memory streaming p99.9 clipping recipes"
    ),
    block_grouping: bool = typer.Option(
        True, help="Use coherent block/SiLU/outlier exclusion groups in Stage 3"
    ),
    patience: int = typer.Option(
        3, min=1, help="Consecutive rejected candidates before stopping greedy loop"
    ),
    runs: int = typer.Option(50, min=1, help="Benchmark iterations for FP32 vs best model"),
    warmup: int = typer.Option(10, min=0, help="Warmup iterations for benchmarking"),
    threads: int = typer.Option(4, min=0, help="ORT intra-op thread count (0 = ORT default)"),
) -> None:
    """Sweep PTQ recipes and run greedy marginal mixed-precision optimization with revert-on-regression."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_model = onnx.load(str(model))
    info = analyze_onnx(model, model=fp32_model)
    inputs = info.get("inputs", [])
    if not inputs:
        raise typer.BadParameter(f"Model {model} declares no graph inputs.")
    inp_meta = inputs[0]
    shape = _resolve_input_shape(inp_meta.get("shape", []), imgsz)
    batches, calib_meta = load_calib_batches_with_meta(
        calib_dir, inp_meta["name"], shape, max_samples=samples, letterbox=letterbox
    )
    op_filter = {s.strip() for s in exclude_op_types.split(",") if s.strip()} or None

    streaming_recipes = (
        tuple(
            r
            for r in STREAMING_PERCENTILE_RECIPES
            if include_a16w8 or r.get("activation_type") != QuantType.QUInt16
        )
        if include_streaming_percentile
        else ()
    )
    recipes = (
        DEFAULT_PTQ_RECIPES
        + (A16W8_PTQ_RECIPES if include_a16w8 else ())
        + streaming_recipes
        + (HISTOGRAM_PTQ_RECIPES if include_histogram_methods else ())
    )
    if include_histogram_methods:
        console.print(
            "[yellow]Warning:[/yellow] Histogram methods (Entropy/Percentile) require substantial RAM for 640x640 models."
        )
    result = optimize_qdq_model(
        model,
        batches,
        out_dir,
        recipes=recipes,
        max_probe_batches=max_probe_batches,
        candidate_pool=candidate_pool,
        max_exclude=max_exclude,
        min_improvement=min_improvement,
        target_composite=target_composite,
        exclude_op_types=op_filter,
        ranking_metric=ranking_metric,
        output_chunk_size=output_chunk_size,
        patience=patience,
        block_grouping=block_grouping,
        fp32_model=fp32_model,
    )

    intra_threads = threads if threads > 0 else None
    runner = OrtRunner()
    fp32_b = runner.benchmark(str(model), runs=runs, warmup=warmup, precision_mode="FP32", intra_op_num_threads=intra_threads, spatial_fallback=imgsz)
    best_b = runner.benchmark(result["best_model_path"], runs=runs, warmup=warmup, precision_mode="BEST_QDQ", intra_op_num_threads=intra_threads, spatial_fallback=imgsz)
    result["calibration"] = calib_meta
    result["benchmarks"] = {"fp32": fp32_b.__dict__, "best_qdq": best_b.__dict__}
    (out_dir / "sweep_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    console.print(
        f"Winning recipe: {result['winning_ptq_recipe']['name']} | "
        f"excluded={len(result['final_policy']['excluded_nodes'])} | "
        f"composite={result['final_policy']['final_composite_score']} | "
        f"stop={result['stop_reason']} | "
        f"FP32 p50={fp32_b.p50_ms}ms vs BEST p50={best_b.p50_ms}ms ({best_b.artifact_mb} MB)"
    )


if __name__ == "__main__":
    app()

