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
from qaas.quant.policy import build_mixed_precision_policy, save_policy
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
    threads: int = typer.Option(0, min=0, help="ORT intra-op thread count (0 = ORT default)"),
    imgsz: int = typer.Option(640, min=1, help="Fallback spatial size for dynamic inputs"),
    per_channel: bool = typer.Option(False, help="Enable per-channel weight quantization"),
    calibrate_method: str = typer.Option(
        "MinMax", help="Calibration method: MinMax, Entropy, Percentile, Distribution"
    ),
    max_probe_batches: int = typer.Option(8, min=1, help="Max batches used for sensitivity scoring"),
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
    info = analyze_onnx(model)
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
        calib_dir, inp_meta["name"], shape, max_samples=samples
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
    )
    (out_dir / "sensitivity_rows.json").write_text(
        json.dumps(sensitivity, indent=2), encoding="utf-8"
    )
    (out_dir / "sensitivity_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    policy = build_mixed_precision_policy(model, sensitivity, top_k_exclude=top_k_exclude)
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


if __name__ == "__main__":
    app()

