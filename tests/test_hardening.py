from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from qaas.backends.base import BenchmarkResult
from qaas.backends.hailo_adapter import compile_hef_via_hailo_venv
from qaas.backends.ort_runner import OrtRunner
from qaas.cli import _resolve_input_shape
from qaas.quant.calib import load_calib_batches_with_meta
from qaas.quant.sensitivity import compute_output_drift
from qaas.report.schema import write_diff_report

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
RUNS_DIR = REPO_ROOT / "runs"


class TestHardening(unittest.TestCase):
    def test_resolve_input_shape_batch_vs_spatial(self) -> None:
        self.assertEqual(_resolve_input_shape(["batch", "3", "H", "W"], 640), (1, 3, 640, 640))
        self.assertEqual(_resolve_input_shape(["0", "3", "320", "320"], 640), (1, 3, 320, 320))
        self.assertEqual(_resolve_input_shape([], 512), (1, 3, 512, 512))

    def test_calib_synthetic_fallback_and_real_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty"
            with self.assertLogs("qaas.quant.calib", level="WARNING"):
                batches, meta = load_calib_batches_with_meta(empty_dir, "images", (1, 3, 16, 16), max_samples=5)
            self.assertEqual(meta["calibration_source"], "synthetic")
            self.assertEqual(len(batches), 5)
            self.assertEqual(batches[0]["images"].shape, (1, 3, 16, 16))

            real_dir = Path(tmp) / "real"
            real_dir.mkdir()
            Image.fromarray(np.zeros((24, 24, 3), dtype=np.uint8)).save(real_dir / "ok.png")
            (real_dir / "bad.png").write_bytes(b"not-an-image")
            with self.assertLogs("qaas.quant.calib", level="WARNING"):
                batches_r, meta_r = load_calib_batches_with_meta(real_dir, "images", (1, 3, 16, 16), max_samples=5)
            self.assertEqual(meta_r["calibration_source"], "real")
            self.assertEqual(len(batches_r), 1)
            self.assertEqual(len(meta_r["skipped_files"]), 1)

            with self.assertRaises(ValueError):
                load_calib_batches_with_meta(empty_dir, "images", (1, 16), max_samples=2)

    def test_ort_runner_signature_and_stats(self) -> None:
        runner = OrtRunner()
        res = runner.benchmark(str(MODELS_DIR / "smoke_conv.onnx"), 10, 2, precision_mode="FP32", intra_op_num_threads=2)
        self.assertEqual(res.runs, 10)
        self.assertEqual(res.warmup, 2)
        self.assertEqual(res.intra_op_threads, 2)
        self.assertIsNotNone(res.min_ms)
        self.assertIsNotNone(res.mean_ms)
        self.assertIsNotNone(res.std_ms)
        self.assertIsNotNone(res.p95_ms)
        self.assertIsNotNone(res.iqr_ms)
        self.assertTrue(res.ort_version)
        self.assertGreater(res.cpu_count, 0)

        with self.assertRaises(FileNotFoundError):
            runner.benchmark(str(MODELS_DIR / "does_not_exist.onnx"), 5, 1)

    def test_compute_output_drift_and_schema(self) -> None:
        batch = {"images": np.random.default_rng(0).random((1, 3, 64, 64), dtype=np.float32)}
        drift = compute_output_drift(
            MODELS_DIR / "chain_conv.onnx",
            RUNS_DIR / "chain" / "model_int8.onnx",
            [batch],
            max_probe_batches=1,
        )
        self.assertIn("output", drift["outputs"])
        self.assertEqual(drift["probe_batches"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            b = BenchmarkResult("ort-cpu", "FP32", 1.0, 2.0, 0.1, "m.onnx", min_ms=0.8, mean_ms=1.1, std_ms=0.2, p95_ms=1.8, runs=10)
            jp, mp = write_diff_report(
                tmp,
                {"model_path": "m.onnx", "num_nodes": 3, "weight_mb": 0.01, "inputs": [], "risky_ops": []},
                b,
                b,
                b,
                {
                    "excluded_nodes": ["conv_stem"],
                    "exclusion_strategy": "quant_producer",
                    "top_sensitive_tensors": [
                        {
                            "tensor": "r1",
                            "match_source": "dq_trace",
                            "producer_node": "relu_stem",
                            "quant_producer_node": "conv_stem",
                            "cosine_drift": 0.3,
                            "mse": 0.1,
                        }
                    ],
                },
                diagnostics={
                    "topology": {"fp32": {"is_linear_chain": True}, "quant_stripped": {"is_linear_chain": True}},
                    "summary": {"matched_pairs": 2, "scored_tensors": 2, "unmapped_fp32_count": 1, "unmapped_quant_count": 0, "skipped_pair_count": 0, "partial_batch_issue_count": 0, "positional_fallback_used": False, "positional_fallback_blocked": False},
                },
                calibration_meta={"calibration_source": "synthetic", "sample_count": 5, "preprocessing": "uniform_random_0_1"},
                output_drift_comparison={"int8_ptq": drift, "mixed_precision": drift},
                runtime_meta={"python_version": "3.14", "ort_version": "1.32", "onnx_version": "1.24", "cpu_count": 8, "intra_op_threads": 2},
            )
            payload = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], "0.2")
            self.assertIn("sensitivity_diagnostics_summary", payload)
            self.assertIn("calibration", payload)
            self.assertIn("output_drift_comparison", payload)
            md = mp.read_text(encoding="utf-8")
            self.assertIn("Sensitivity Diagnostics Summary", md)
            self.assertIn("End-to-End Output Drift", md)
            self.assertIn("Top Sensitive Tensors", md)

    def test_hailo_adapter_contract_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            missing = compile_hef_via_hailo_venv(t / "nope.onnx", t / "out.hef")
            self.assertEqual(missing["status"], "error")
            self.assertEqual(missing["error_stage"], "io")

            onnx_f = t / "m.onnx"
            onnx_f.write_bytes(b"fake")
            skipped = compile_hef_via_hailo_venv(
                onnx_f, t / "out.hef", hailo_python=t / "no_py", worker_script=t / "no_script.py"
            )
            self.assertEqual(skipped["status"], "skipped")
            self.assertEqual(skipped["contract_version"], "1.0")

            fake_py = t / "py"
            fake_script = t / "worker.py"
            fake_py.write_text("", encoding="utf-8")
            fake_script.write_text("", encoding="utf-8")

            with mock.patch(
                "qaas.backends.hailo_adapter.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd=["py"], timeout=5),
            ):
                tout = compile_hef_via_hailo_venv(
                    onnx_f, t / "out.hef", hailo_python=fake_py, worker_script=fake_script, timeout_s=5
                )
            self.assertEqual(tout["status"], "error")
            self.assertEqual(tout["error_stage"], "timeout")

            cp = subprocess.CompletedProcess(
                args=["py"], returncode=0, stdout='{"compiler_version":"3.29.0","status":"ok"}\n', stderr=""
            )
            with mock.patch("qaas.backends.hailo_adapter.subprocess.run", return_value=cp):
                missing_hef = compile_hef_via_hailo_venv(
                    onnx_f, t / "missing.hef", hailo_python=fake_py, worker_script=fake_script
                )
            self.assertEqual(missing_hef["status"], "error")
            self.assertEqual(missing_hef["error_stage"], "io")
            self.assertEqual(missing_hef["compiler_version"], "3.29.0")


if __name__ == "__main__":
    unittest.main()
