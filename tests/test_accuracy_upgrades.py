from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationMethod, QuantType

from qaas.quant.optimizer import optimize_qdq_model
from qaas.quant.policy import build_semantic_candidate_groups, detect_weight_bias_outliers
from qaas.quant.streaming_calib import compute_streaming_percentile_cache

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


class TestAccuracyUpgrades(unittest.TestCase):
    def test_detect_weight_bias_outliers_catches_yolo11n_qkv(self) -> None:
        outliers = detect_weight_bias_outliers(MODELS_DIR / "yolo11n.onnx")
        self.assertTrue(outliers)
        self.assertEqual(outliers[0]["node"], "/model.10/m/m.0/attn/qkv/conv/Conv")
        self.assertGreater(outliers[0]["bias_scale_ratio"], 1e6)

    def test_build_semantic_candidate_groups_yolo11n(self) -> None:
        groups = build_semantic_candidate_groups(MODELS_DIR / "yolo11n.onnx", [], max_groups=6)
        names = [g["name"] for g in groups]
        self.assertTrue(any(n.startswith("outlier:/model.10/m/m.0/attn/qkv/conv/Conv") for n in names))
        self.assertIn("block:cls_head_cv3_convs", names)
        self.assertTrue(any("/attn" in n for n in names))

    def test_streaming_percentile_cache_format_and_clipping(self) -> None:
        rng = np.random.default_rng(1)
        batches = []
        for i in range(10):
            arr = rng.normal(0.0, 0.2, (1, 3, 64, 64)).astype(np.float32)
            if i == 0:
                arr[0, 0, 0, 0] = 50.0  # extreme single-pixel outlier
            batches.append({"images": arr})
        with tempfile.TemporaryDirectory() as tmp:
            cache_p = Path(tmp) / "stream.cache"
            out = compute_streaming_percentile_cache(
                MODELS_DIR / "chain_conv.onnx",
                batches,
                cache_p,
                percentile=99.5,
                num_bins=1024,
            )
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["CLS"], "TensorsData")
            self.assertEqual(payload["calibration_method"]["CLS"], "CalibrationMethod")
            self.assertIs(payload["smooth_quant"], False)
            self.assertIn("images", payload["data"])
            self.assertIn("r1", payload["data"])
            hi = payload["data"]["images"]["highest"]["data"][0]
            # Outlier 50.0 must be clipped far below raw max.
            self.assertLess(hi, 10.0)

    def test_streaming_percentile_end_to_end_optimizer_a8w8(self) -> None:
        rng = np.random.default_rng(3)
        batches = []
        for i in range(6):
            arr = rng.normal(0.0, 0.25, (1, 3, 64, 64)).astype(np.float32)
            if i == 0:
                arr[0, 0, 0, 0] = 40.0
            batches.append({"images": arr})
        recipes = [
            {
                "name": "a8w8_minmax",
                "method": CalibrationMethod.MinMax,
                "per_channel": True,
                "exclude_head_tail": False,
                "activation_type": QuantType.QUInt8,
                "weight_type": QuantType.QInt8,
            },
            {
                "name": "a8w8_p999",
                "method": CalibrationMethod.MinMax,
                "per_channel": True,
                "exclude_head_tail": False,
                "activation_type": QuantType.QUInt8,
                "weight_type": QuantType.QInt8,
                "streaming_percentile": 99.9,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            res = optimize_qdq_model(
                MODELS_DIR / "chain_conv.onnx",
                batches,
                Path(tmp) / "opt_stream",
                recipes=recipes,
                max_probe_batches=3,
                candidate_pool=2,
                max_exclude=0,
            )
            by_name = {s["name"]: s for s in res["sweep_results"]}
            self.assertEqual(by_name["a8w8_minmax"]["status"], "ok")
            self.assertEqual(by_name["a8w8_p999"]["status"], "ok")
            self.assertEqual(by_name["a8w8_p999"]["method"], "streaming_p99.9")

    def test_streaming_percentile_unclipped_substrings_preserves_minmax(self) -> None:
        rng = np.random.default_rng(4)
        batches = []
        for i in range(8):
            arr = rng.normal(0.0, 0.2, (1, 3, 64, 64)).astype(np.float32)
            if i == 0:
                arr[0, 0, 0, 0] = 50.0
            batches.append({"images": arr})
        with tempfile.TemporaryDirectory() as tmp:
            cache_p = Path(tmp) / "stream_safe.cache"
            out = compute_streaming_percentile_cache(
                MODELS_DIR / "chain_conv.onnx",
                batches,
                cache_p,
                percentile=99.5,
                num_bins=1024,
                unclipped_substrings=("images",),
            )
            payload = json.loads(out.read_text(encoding="utf-8"))
            # "images" matches unclipped_substrings so outlier 50.0 is preserved exactly.
            self.assertGreaterEqual(payload["data"]["images"]["highest"]["data"][0], 49.9)
            self.assertIn("r1", payload["data"])

    def test_a16w8_and_patience_optimizer_chain(self) -> None:
        rng = np.random.default_rng(2)
        batches = [{"images": rng.random((1, 3, 64, 64), dtype=np.float32)} for _ in range(4)]
        recipes = [
            {
                "name": "a8w8_sym",
                "method": CalibrationMethod.MinMax,
                "per_channel": True,
                "exclude_head_tail": False,
                "activation_type": QuantType.QInt8,
                "weight_type": QuantType.QInt8,
            },
            {
                "name": "a16w8_pc",
                "method": CalibrationMethod.MinMax,
                "per_channel": True,
                "exclude_head_tail": False,
                "activation_type": QuantType.QUInt16,
                "weight_type": QuantType.QInt8,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            res = optimize_qdq_model(
                MODELS_DIR / "chain_conv.onnx",
                batches,
                Path(tmp) / "opt",
                recipes=recipes,
                max_probe_batches=2,
                candidate_pool=4,
                max_exclude=2,
                patience=3,
                block_grouping=True,
            )
            self.assertTrue((Path(tmp) / "opt" / "model_best.onnx").exists())
            self.assertEqual(len(res["sweep_results"]), 2)
            self.assertIn("ok", {s["status"] for s in res["sweep_results"]})
            md = (Path(tmp) / "opt" / "optimization_report.md").read_text(encoding="utf-8")
            self.assertIn("Outer PTQ Recipe Sweep (Pareto Table)", md)


if __name__ == "__main__":
    unittest.main()
