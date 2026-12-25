from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import onnxruntime as ort
import typer
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from rich.console import Console
from rich.table import Table

from qaas.analyzer.graph_info import analyze_onnx
from qaas.backends.ort_runner import OrtRunner
from qaas.quant.calib import DictCalibrationDataReader, load_calib_batches
from qaas.quant.policy import build_mixed_precision_policy, save_policy
from qaas.quant.sensitivity import analyze_layer_sensitivity
from qaas.report.schema import write_diff_report

app = typer.Typer(help="QaaS Engine: ONNX graph analysis, sensitivity profiling, and diff reports.")
console = Console()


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
    samples: int = typer.Option(32, help="Number of calibration samples"),
    top_k_exclude: int = typer.Option(10, help="Nodes to exclude in mixed-precision policy"),
    runs: int = typer.Option(25, help="Benchmark iterations per variant"),
) -> None:
    """Run FP32 baseline, INT8 PTQ, sensitivity scoring, mixed-precision export, and diff report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info = analyze_onnx(model)

    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = tuple(d if isinstance(d, int) and d > 0 else 640 for d in (inp.shape or [1, 3, 640, 640]))
    batches = load_calib_batches(calib_dir, inp.name, shape, max_samples=samples)

    int8_path = out_dir / "model_int8.onnx"
    quantize_static(
        model_input=str(model),
        model_output=str(int8_path),
        calibration_data_reader=DictCalibrationDataReader(batches),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    sensitivity, diagnostics = analyze_layer_sensitivity(model, int8_path, batches, out_dir)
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
        nodes_to_exclude=policy["excluded_nodes"],
    )

    runner = OrtRunner()
    fp32_bench = runner.benchmark(str(model), precision_mode="FP32", runs=runs)
    int8_bench = runner.benchmark(str(int8_path), precision_mode="INT8_PTQ", runs=runs)
    mixed_bench = runner.benchmark(str(mixed_path), precision_mode="MIXED_QDQ", runs=runs)

    json_path, md_path = write_diff_report(
        out_dir, info, fp32_bench, int8_bench, mixed_bench, policy
    )

    table = Table(title="QaaS Benchmark Summary")
    table.add_column("Variant")
    table.add_column("p50 (ms)", justify="right")
    table.add_column("p99 (ms)", justify="right")
    table.add_column("Size (MB)", justify="right")
    for row in (fp32_bench, int8_bench, mixed_bench):
        table.add_row(row.precision_mode, str(row.p50_ms), str(row.p99_ms), str(row.artifact_mb))
    console.print(table)
    console.print(f"Saved report: {md_path} and {json_path}")


if __name__ == "__main__":
    app()

