from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from qaas.quant.policy import build_mixed_precision_policy
from qaas.quant.sensitivity import (
    _build_tensor_topology,
    analyze_layer_sensitivity,
    score_layer_sensitivity,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
RUNS_DIR = REPO_ROOT / "runs"


def _make_linear_model(path: Path, prefix: str, *, opset: int = 13) -> Path:
    rng = np.random.default_rng(7)
    w1 = numpy_helper.from_array(rng.normal(0, 0.2, (4, 3, 3, 3)).astype(np.float32), f"{prefix}_w1")
    w2 = numpy_helper.from_array(rng.normal(0, 0.2, (4, 4, 3, 3)).astype(np.float32), f"{prefix}_w2")
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info(f"{prefix}_out", TensorProto.FLOAT, [1, 4, 8, 8])
    nodes = [
        helper.make_node("Conv", ["images", f"{prefix}_w1"], [f"{prefix}_c1"], name=f"{prefix}_conv1", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", [f"{prefix}_c1"], [f"{prefix}_r1"], name=f"{prefix}_relu1"),
        helper.make_node("Conv", [f"{prefix}_r1", f"{prefix}_w2"], [f"{prefix}_out"], name=f"{prefix}_conv2", pads=[1, 1, 1, 1]),
    ]
    graph = helper.make_graph(nodes, f"{prefix}_graph", [x], [y], initializer=[w1, w2])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def _make_branched_model(path: Path, prefix: str, *, opset: int = 13) -> Path:
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 4, 4, 4])
    y = helper.make_tensor_value_info(f"{prefix}_out", TensorProto.FLOAT, [1, 4, 4, 4])
    nodes = [
        helper.make_node("Split", ["images"], [f"{prefix}_s0", f"{prefix}_s1"], name=f"{prefix}_split", axis=1),
        helper.make_node("Relu", [f"{prefix}_s0"], [f"{prefix}_a0"], name=f"{prefix}_relu0"),
        helper.make_node("Relu", [f"{prefix}_s1"], [f"{prefix}_a1"], name=f"{prefix}_relu1"),
        helper.make_node("Add", [f"{prefix}_a0", f"{prefix}_a1"], [f"{prefix}_sum"], name=f"{prefix}_add"),
        helper.make_node("Concat", [f"{prefix}_sum", f"{prefix}_a1"], [f"{prefix}_out"], name=f"{prefix}_concat", axis=1),
    ]
    graph = helper.make_graph(nodes, f"{prefix}_branched", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def _make_unnamed_conv_model(path: Path) -> Path:
    rng = np.random.default_rng(1)
    w1 = numpy_helper.from_array(rng.normal(0, 0.2, (3, 3, 1, 1)).astype(np.float32), "w1")
    w2 = numpy_helper.from_array(rng.normal(0, 0.2, (3, 3, 1, 1)).astype(np.float32), "w2")
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 4, 4])
    y = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 4, 4])
    nodes = [
        helper.make_node("Conv", ["images", "w1"], ["t1"]),
        helper.make_node("Conv", ["t1", "w2"], ["out"]),
    ]
    graph = helper.make_graph(nodes, "unnamed_graph", [x], [y], initializer=[w1, w2])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def _make_guard_models(fp32_path: Path, quant_path: Path) -> None:
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 4])
    y1 = helper.make_tensor_value_info("good", TensorProto.FLOAT, [1, 4])
    y2 = helper.make_tensor_value_info("bad_shape", TensorProto.FLOAT, [1, 4])
    y3 = helper.make_tensor_value_info("bad_dtype", TensorProto.FLOAT, [1, 4])
    y4 = helper.make_tensor_value_info("bad_nan", TensorProto.FLOAT, [1, 4])
    zero = numpy_helper.from_array(np.array([0.0], dtype=np.float32), "zero")
    nan_const = numpy_helper.from_array(np.full((1, 4), np.nan, dtype=np.float32), "nan_arr")

    fp32_nodes = [
        helper.make_node("Relu", ["images"], ["good"], name="n_good"),
        helper.make_node("Identity", ["images"], ["bad_shape"], name="n_shape"),
        helper.make_node("Identity", ["images"], ["bad_dtype"], name="n_dtype"),
        helper.make_node("Identity", ["images"], ["bad_nan"], name="n_nan"),
    ]
    fp32_model = helper.make_model(
        helper.make_graph(fp32_nodes, "guard_fp32", [x], [y1, y2, y3, y4], initializer=[zero, nan_const]),
        opset_imports=[helper.make_opsetid("", 13)],
    )
    fp32_model.ir_version = 8
    onnx.save(fp32_model, str(fp32_path))

    # Quant variant introduces shape mismatch, bool dtype mismatch, and NaN output.
    q_y2 = helper.make_tensor_value_info("bad_shape", TensorProto.FLOAT, [1, 2])
    q_y3 = helper.make_tensor_value_info("bad_dtype", TensorProto.BOOL, [1, 4])
    slice_starts = numpy_helper.from_array(np.array([0], dtype=np.int64), "starts")
    slice_ends = numpy_helper.from_array(np.array([2], dtype=np.int64), "ends")
    slice_axes = numpy_helper.from_array(np.array([1], dtype=np.int64), "axes")
    quant_nodes = [
        helper.make_node("Relu", ["images"], ["good"], name="n_good"),
        helper.make_node("Slice", ["images", "starts", "ends", "axes"], ["bad_shape"], name="n_shape"),
        helper.make_node("Greater", ["images", "zero"], ["bad_dtype"], name="n_dtype"),
        helper.make_node("Add", ["images", "nan_arr"], ["bad_nan"], name="n_nan"),
    ]
    quant_model = helper.make_model(
        helper.make_graph(
            quant_nodes,
            "guard_quant",
            [x],
            [y1, q_y2, q_y3, y4],
            initializer=[zero, nan_const, slice_starts, slice_ends, slice_axes],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )
    quant_model.ir_version = 8
    onnx.save(quant_model, str(quant_path))


class TestSensitivityMapping(unittest.TestCase):
    def test_contract_shape_and_sort(self) -> None:
        batch = {"images": np.random.default_rng(0).random((1, 3, 64, 64), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            rows, diag = analyze_layer_sensitivity(
                MODELS_DIR / "chain_conv.onnx",
                RUNS_DIR / "chain" / "model_int8.onnx",
                [batch],
                tmp,
            )
            wrapper_rows = score_layer_sensitivity(
                MODELS_DIR / "chain_conv.onnx",
                RUNS_DIR / "chain" / "model_int8.onnx",
                [batch],
                tmp,
            )
            self.assertEqual(rows, wrapper_rows)
            self.assertTrue(rows)
            self.assertFalse((Path(tmp) / "_sensitivity_tmp").exists())
            for row in rows:
                for key in (
                    "tensor",
                    "cosine_drift",
                    "mse",
                    "quant_tensor",
                    "match_source",
                    "producer_node",
                    "consumer_nodes",
                    "quant_producer_node",
                    "quant_consumer_nodes",
                ):
                    self.assertIn(key, row)
                self.assertIn(row["match_source"], {"exact", "dq_trace", "linear_positional"})
            keys = [(r["cosine_drift"], r["mse"]) for r in rows]
            self.assertEqual(keys, sorted(keys, reverse=True))
            self.assertEqual(diag["summary"]["scored_tensors"], len(rows))

    def test_temp_dir_cleanup_on_exception(self) -> None:
        batch = {"images": np.zeros((1, 3, 64, 64), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch(
                "qaas.quant.sensitivity.ort.InferenceSession.run",
                side_effect=RuntimeError("boom"),
            ):
                with self.assertRaises(RuntimeError):
                    analyze_layer_sensitivity(
                        MODELS_DIR / "smoke_conv.onnx",
                        RUNS_DIR / "smoke" / "model_int8.onnx",
                        [batch],
                        tmp,
                    )
            self.assertFalse((Path(tmp) / "_sensitivity_tmp").exists())

    def test_feed_filtering(self) -> None:
        batch = {
            "images": np.random.default_rng(2).random((1, 3, 64, 64), dtype=np.float32),
            "unused_extra_input": np.zeros((1, 1), dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as tmp:
            rows, _ = analyze_layer_sensitivity(
                MODELS_DIR / "smoke_conv.onnx",
                RUNS_DIR / "smoke" / "model_int8.onnx",
                [batch],
                tmp,
            )
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["tensor"], "output")

    def test_smoke_conv_scores_graph_output(self) -> None:
        batch = {"images": np.random.default_rng(3).random((1, 3, 64, 64), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            rows, diag = analyze_layer_sensitivity(
                MODELS_DIR / "smoke_conv.onnx",
                RUNS_DIR / "smoke" / "model_int8.onnx",
                [batch],
                tmp,
            )
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["tensor"], "output")
            self.assertEqual(row["quant_tensor"], "output")
            self.assertEqual(row["match_source"], "exact")
            self.assertEqual(row["producer_node"], "Conv_0")
            self.assertEqual(row["consumer_nodes"], [])
            self.assertEqual(diag["unmapped_fp32_tensors"], [])
            self.assertEqual(diag["unmapped_quant_tensors"], [])
            self.assertIn("conv_w_DequantizeLinear_Output", diag["ignored_tensors"]["weight_dq"])
            self.assertIn("images_DequantizeLinear_Output", diag["ignored_tensors"]["graph_input_dq"])
            self.assertIn("output_QuantizeLinear_Input", diag["ignored_tensors"]["pre_q_matched"])

    def test_chain_conv_fusion_and_node_mapping(self) -> None:
        batch = {"images": np.random.default_rng(4).random((1, 3, 64, 64), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            rows, diag = analyze_layer_sensitivity(
                MODELS_DIR / "chain_conv.onnx",
                RUNS_DIR / "chain" / "model_int8.onnx",
                [batch],
                tmp,
            )
            by_tensor = {r["tensor"]: r for r in rows}
            self.assertIn("r1", by_tensor)
            self.assertIn("output", by_tensor)
            r1 = by_tensor["r1"]
            self.assertEqual(r1["match_source"], "dq_trace")
            self.assertEqual(r1["quant_tensor"], "r1_DequantizeLinear_Output")
            self.assertEqual(r1["producer_node"], "relu_stem")
            self.assertEqual(r1["consumer_nodes"], ["conv_head"])
            self.assertEqual(r1["quant_producer_node"], "conv_stem")
            self.assertEqual(r1["quant_consumer_nodes"], ["conv_head"])
            self.assertIn("r1", diag["ignored_tensors"]["pre_q_matched"])

            unmapped_fp32 = {u["tensor"]: u for u in diag["unmapped_fp32_tensors"]}
            self.assertIn("c1", unmapped_fp32)
            self.assertEqual(unmapped_fp32["c1"]["producer_node"], "conv_stem")
            self.assertEqual(unmapped_fp32["c1"]["consumer_nodes"], ["relu_stem"])
            self.assertEqual(unmapped_fp32["c1"]["reason"], "fused_or_missing")
            self.assertTrue(diag["topology"]["fp32"]["is_linear_chain"])
            self.assertTrue(diag["topology"]["quant_stripped"]["is_linear_chain"])

    def test_branched_graph_blocks_positional_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fp32_p = _make_branched_model(Path(tmp) / "fp32.onnx", "fp")
            quant_p = _make_branched_model(Path(tmp) / "quant.onnx", "qt")
            batch = {"images": np.random.default_rng(5).random((1, 4, 4, 4), dtype=np.float32)}
            with self.assertLogs("qaas.quant.sensitivity", level="WARNING"):
                rows, diag = analyze_layer_sensitivity(fp32_p, quant_p, [batch], tmp)
            self.assertEqual(rows, [])
            self.assertFalse(diag["topology"]["fp32"]["is_linear_chain"])
            self.assertTrue(diag["summary"]["positional_fallback_blocked"])
            self.assertFalse(diag["summary"]["positional_fallback_used"])
            self.assertTrue(diag["unmapped_fp32_tensors"])
            self.assertTrue(diag["unmapped_quant_tensors"])
            self.assertTrue(
                all(u["reason"] == "branched_positional_blocked" for u in diag["unmapped_fp32_tensors"])
            )
            self.assertTrue(
                all(u["reason"] == "branched_positional_blocked" for u in diag["unmapped_quant_tensors"])
            )

    def test_linear_chain_positional_fallback_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fp32_p = _make_linear_model(Path(tmp) / "fp32.onnx", "fp")
            quant_p = _make_linear_model(Path(tmp) / "quant.onnx", "qt")
            batch = {"images": np.random.default_rng(6).random((1, 3, 8, 8), dtype=np.float32)}
            rows, diag = analyze_layer_sensitivity(fp32_p, quant_p, [batch], tmp)
            self.assertTrue(diag["topology"]["fp32"]["is_linear_chain"])
            self.assertTrue(diag["topology"]["quant_stripped"]["is_linear_chain"])
            self.assertTrue(diag["summary"]["positional_fallback_used"])
            self.assertFalse(diag["summary"]["positional_fallback_blocked"])
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(r["match_source"] == "linear_positional" for r in rows))

    def test_dtype_shape_non_finite_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fp32_p = Path(tmp) / "fp32.onnx"
            quant_p = Path(tmp) / "quant.onnx"
            _make_guard_models(fp32_p, quant_p)
            batch = {"images": np.array([[1.0, -2.0, 3.0, -4.0]], dtype=np.float32)}
            rows, diag = analyze_layer_sensitivity(fp32_p, quant_p, [batch], tmp)
            self.assertEqual([r["tensor"] for r in rows], ["good"])
            skipped = {s["tensor"]: s["reason"] for s in diag["skipped_pairs"]}
            self.assertEqual(skipped["bad_shape"], "shape_mismatch")
            self.assertEqual(skipped["bad_dtype"], "dtype_mismatch")
            self.assertEqual(skipped["bad_nan"], "non_finite")

    def test_policy_avoids_unnamed_node_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_p = _make_unnamed_conv_model(Path(tmp) / "unnamed.onnx")
            rows = [
                {
                    "tensor": "t1",
                    "cosine_drift": 0.5,
                    "mse": 0.1,
                    "producer_node": "Conv_0",
                },
                {
                    "tensor": "out",
                    "cosine_drift": 0.4,
                    "mse": 0.05,
                    "producer_node": "Conv_1",
                },
            ]
            policy = build_mixed_precision_policy(model_p, rows, top_k_exclude=5)
            # Synthetic labels like "Conv_0" and colliding "Conv" must not be emitted.
            self.assertEqual(policy["excluded_nodes"], [])

    def test_yolo11n_topology_is_non_linear(self) -> None:
        model = onnx.load(str(MODELS_DIR / "yolo11n.onnx"))
        topo = _build_tensor_topology(model, transparent_qdq=False)
        self.assertFalse(topo["is_linear_chain"])
        self.assertEqual(topo["fan_out_gt1_tensors"], 115)
        self.assertEqual(topo["fan_in_gt1_nodes"], 116)
        self.assertEqual(topo["multi_output_nodes"], 10)
        self.assertEqual(topo["producers"]["output0"], "/model.23/Concat_3")
        self.assertEqual(topo["consumers"]["output0"], [])


if __name__ == "__main__":
    unittest.main()
