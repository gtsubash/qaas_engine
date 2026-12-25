from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnxruntime.quantization import CalibrationMethod
from PIL import Image

from qaas.quant.calib import letterbox_rgb, load_calib_batches_with_meta
from qaas.quant.optimizer import optimize_qdq_model
from qaas.quant.policy import build_mixed_precision_policy, detect_yolo_head_tail_nodes
from qaas.quant.sensitivity import (
    _pair_metrics,
    compute_output_drift,
    score_marginal_sensitivity,
)
from scripts.eval_coco_map import compute_coco_map, decode_yolo_output, nms_class_aware

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


class TestQdqPhases(unittest.TestCase):
    def test_letterbox_rgb_aspect_and_pad(self) -> None:
        img = Image.fromarray(np.full((100, 200, 3), 255, dtype=np.uint8))
        arr, scale, (pad_x, pad_y) = letterbox_rgb(img, 64, 64, pad_value=114)
        self.assertEqual(arr.shape, (64, 64, 3))
        self.assertAlmostEqual(scale, 64 / 200, places=4)
        self.assertEqual(pad_x, 0.0)
        self.assertAlmostEqual(pad_y, 16.0, places=1)
        # Top padded bar must equal 114 / 255.
        self.assertAlmostEqual(float(arr[0, 32, 0]), 114.0 / 255.0, places=4)
        # Center image area must equal 1.0.
        self.assertAlmostEqual(float(arr[32, 32, 0]), 1.0, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            img.save(d / "sample.png")
            batches, meta = load_calib_batches_with_meta(
                d, "images", (1, 3, 64, 64), max_samples=2, letterbox=True
            )
            self.assertEqual(meta["preprocessing"], "letterbox_rgb_0_1")
            self.assertTrue(meta["letterbox"])
            self.assertEqual(batches[0]["images"].shape, (1, 3, 64, 64))

    def test_pair_metrics_nmse_and_sqnr(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        m_exact = _pair_metrics(a, a)
        self.assertEqual(m_exact["cosine_drift"], 0.0)
        self.assertEqual(m_exact["mse"], 0.0)
        self.assertEqual(m_exact["nmse"], 0.0)
        self.assertEqual(m_exact["sqnr_db"], 100.0)

        b = a + 0.1
        m_err = _pair_metrics(a, b)
        self.assertAlmostEqual(m_err["mse"], 0.01, places=5)
        self.assertGreater(m_err["nmse"], 0.0)
        self.assertGreater(m_err["sqnr_db"], 20.0)
        self.assertLess(m_err["sqnr_db"], 40.0)

        z = np.zeros((4,), dtype=np.float32)
        m_zero = _pair_metrics(z, z)
        self.assertEqual(m_zero["cosine_drift"], 0.0)
        self.assertEqual(m_zero["nmse"], 0.0)
        self.assertEqual(m_zero["sqnr_db"], 100.0)

    def test_compute_output_drift_head_breakdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fp32_p = Path(tmp) / "fp32.onnx"
            q_p = Path(tmp) / "q.onnx"
            x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 84, 100])
            y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 84, 100])
            m1 = helper.make_model(
                helper.make_graph([helper.make_node("Identity", ["images"], ["output0"])], "g1", [x], [y]),
                opset_imports=[helper.make_opsetid("", 17)],
            )
            m1.ir_version = 8
            onnx.save(m1, str(fp32_p))

            # Add perturbation to box channels only ([:, :4, :])
            offset = np.zeros((1, 84, 100), dtype=np.float32)
            offset[:, :4, :] = 1.0
            off_init = onnx.numpy_helper.from_array(offset, "off")
            m2 = helper.make_model(
                helper.make_graph(
                    [helper.make_node("Add", ["images", "off"], ["output0"])],
                    "g2",
                    [x],
                    [y],
                    initializer=[off_init],
                ),
                opset_imports=[helper.make_opsetid("", 17)],
            )
            m2.ir_version = 8
            onnx.save(m2, str(q_p))

            batch = {"images": np.random.default_rng(1).random((1, 84, 100), dtype=np.float32)}
            res = compute_output_drift(fp32_p, q_p, [batch], max_probe_batches=1)
            hb = res["outputs"]["output0"]["head_breakdown"]
            self.assertAlmostEqual(hb["box"]["mse"], 1.0, places=5)
            self.assertEqual(hb["class"]["mse"], 0.0)
            self.assertGreater(hb["composite_score"], 0.0)

    def test_detect_yolo_head_tail_nodes(self) -> None:
        v8_tail = set(detect_yolo_head_tail_nodes(MODELS_DIR / "yolov8n.onnx"))
        self.assertIn("/model.22/Concat_3", v8_tail)
        self.assertIn("/model.22/Mul_2", v8_tail)
        self.assertIn("/model.22/Sigmoid", v8_tail)
        self.assertIn("/model.22/Sub_1", v8_tail)
        self.assertFalse(any(n.endswith("/Conv") for n in v8_tail))

        v11_tail = set(detect_yolo_head_tail_nodes(MODELS_DIR / "yolo11n.onnx"))
        self.assertIn("/model.23/Concat_3", v11_tail)
        self.assertIn("/model.23/Mul_2", v11_tail)
        self.assertIn("/model.23/Sigmoid", v11_tail)
        self.assertIn("/model.23/Sub_1", v11_tail)

    def test_policy_ranking_metric_min_mse_and_extra_nodes(self) -> None:
        rows = [
            {
                "tensor": "low_mse_high_cos",
                "cosine_drift": 0.9,
                "mse": 0.00001,
                "nmse": 0.01,
                "sqnr_db": 20.0,
                "producer_node": "relu_stem",
                "quant_producer_node": "relu_stem",
            },
            {
                "tensor": "high_mse",
                "cosine_drift": 0.1,
                "mse": 2.5,
                "nmse": 0.5,
                "sqnr_db": 3.0,
                "producer_node": "conv_head",
                "quant_producer_node": "conv_head",
            },
        ]
        pol = build_mixed_precision_policy(
            MODELS_DIR / "chain_conv.onnx",
            rows,
            top_k_exclude=1,
            ranking_metric="nmse",
            min_mse=0.01,
            extra_excluded_nodes=["conv_stem"],
        )
        self.assertEqual(pol["excluded_nodes"], ["conv_stem", "conv_head"])
        self.assertEqual(pol["ranking_metric"], "nmse")

    def test_marginal_sensitivity_and_optimizer_chain(self) -> None:
        rng = np.random.default_rng(7)
        batches = [{"images": rng.random((1, 3, 64, 64), dtype=np.float32)} for _ in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            marg = score_marginal_sensitivity(
                MODELS_DIR / "chain_conv.onnx",
                ["conv_stem", "conv_head"],
                batches,
                tmp,
                max_probe_batches=2,
            )
            self.assertEqual(len(marg), 2)
            self.assertIn("delta_composite", marg[0])
            self.assertGreaterEqual(marg[0]["delta_composite"], marg[1]["delta_composite"])

            recipes = [
                {"name": "minmax_pt", "method": CalibrationMethod.MinMax, "per_channel": False, "exclude_head_tail": False},
                {"name": "minmax_pc", "method": CalibrationMethod.MinMax, "per_channel": True, "exclude_head_tail": False},
            ]
            res = optimize_qdq_model(
                MODELS_DIR / "chain_conv.onnx",
                batches,
                Path(tmp) / "opt",
                recipes=recipes,
                max_probe_batches=2,
                candidate_pool=2,
                max_exclude=2,
                min_improvement=1e-6,
            )
            self.assertTrue((Path(tmp) / "opt" / "model_best.onnx").exists())
            self.assertTrue((Path(tmp) / "opt" / "optimization_report.md").exists())
            self.assertTrue((Path(tmp) / "opt" / "sweep_results.json").exists())
            self.assertEqual(len(res["sweep_results"]), 2)
            self.assertLessEqual(
                res["final_policy"]["final_composite_score"],
                res["winning_ptq_recipe"]["composite_score"],
            )

    def test_eval_coco_map_nms_and_perfect_ap(self) -> None:
        boxes = np.array([[10, 10, 50, 50], [11, 11, 51, 51], [100, 100, 150, 150]], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        cls_ids = np.array([0, 0, 1], dtype=np.int64)
        kb, ks, kc = nms_class_aware(boxes, scores, cls_ids, iou_thresh=0.5)
        self.assertEqual(len(kb), 2)
        self.assertEqual(kc.tolist(), [0, 1])

        raw = np.zeros((1, 84, 100), dtype=np.float32)
        raw[0, :4, 0] = [32.0, 32.0, 20.0, 20.0]
        raw[0, 4 + 3, 0] = 0.95
        db, ds, dc = decode_yolo_output(raw, scale=1.0, pad=(0.0, 0.0), orig_wh=(64, 64), conf_thresh=0.5)
        self.assertEqual(len(db), 1)
        self.assertEqual(int(dc[0]), 3)

        gt_box = np.array([[22.0, 22.0, 42.0, 42.0]], dtype=np.float32)
        ap = compute_coco_map(
            {1: [(100, 0.95, gt_box[0])]},
            {1: {100: (gt_box, np.array([False]))}},
        )
        self.assertAlmostEqual(ap["mAP50"], 1.0, places=5)
        self.assertAlmostEqual(ap["mAP50_95"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
