from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from qaas.analyzer.graph_info import analyze_onnx
from qaas.backends.hailo_adapter import compile_hef_via_hailo_venv
from qaas.quant.policy import build_mixed_precision_policy, detect_yolo_head_tail_nodes
from qaas.quant.sensitivity import (
    _analyze_quant_qdq,
    _build_tensor_topology,
    _match_tensors,
    analyze_layer_sensitivity,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
RUNS_DIR = REPO_ROOT / "runs"


class TestGapsFixes(unittest.TestCase):
    def test_yolo11n_fan_out_parity(self) -> None:
        fp32 = onnx.load(str(MODELS_DIR / "yolo11n.onnx"))
        quant = onnx.load(str(RUNS_DIR / "yolo11n_real" / "model_int8.onnx"))
        fp32_topo = _build_tensor_topology(fp32, transparent_qdq=False)
        q_topo = _build_tensor_topology(quant, transparent_qdq=True)
        self.assertEqual(fp32_topo["fan_out_gt1_tensors"], 115)
        self.assertEqual(q_topo["fan_out_gt1_tensors"], fp32_topo["fan_out_gt1_tensors"])

    def test_multihop_qdq_tracing(self) -> None:
        x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 4])
        y = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])
        s = numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s")
        zp = numpy_helper.from_array(np.array(0, dtype=np.uint8), "zp")
        nodes = [
            helper.make_node("Relu", ["images"], ["act"], name="relu0"),
            helper.make_node("QuantizeLinear", ["act", "s", "zp"], ["q1"], name="ql1"),
            helper.make_node("DequantizeLinear", ["q1", "s", "zp"], ["dq1"], name="dql1"),
            helper.make_node("QuantizeLinear", ["dq1", "s", "zp"], ["q2"], name="ql2"),
            helper.make_node("DequantizeLinear", ["q2", "s", "zp"], ["dq2"], name="dql2"),
            helper.make_node("Identity", ["dq2"], ["out"], name="id0"),
        ]
        m = helper.make_model(
            helper.make_graph(nodes, "mh", [x], [y], initializer=[s, zp]),
            opset_imports=[helper.make_opsetid("", 13)],
        )
        m.ir_version = 8
        info = _analyze_quant_qdq(m)
        self.assertEqual(info["dq_to_orig"]["dq2"], "act")
        self.assertEqual(info["dq_role"]["dq2"], "activation_dq")

    def test_constant_bias_add_stays_linear(self) -> None:
        x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 4])
        y = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])
        bias = numpy_helper.from_array(np.ones((1, 4), dtype=np.float32), "bias")
        nodes = [
            helper.make_node("Relu", ["images"], ["r"], name="relu0"),
            helper.make_node("Add", ["r", "bias"], ["out"], name="add_bias"),
        ]
        m = helper.make_model(
            helper.make_graph(nodes, "lin_bias", [x], [y], initializer=[bias]),
            opset_imports=[helper.make_opsetid("", 13)],
        )
        m.ir_version = 8
        topo = _build_tensor_topology(m, transparent_qdq=False)
        self.assertTrue(topo["is_linear_chain"])
        self.assertEqual(topo["branch_ops"], [])

    def test_duplicate_target_deterministic_order(self) -> None:
        x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 4])
        y = helper.make_tensor_value_info("act", TensorProto.FLOAT, [1, 4])
        s = numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s")
        zp = numpy_helper.from_array(np.array(0, dtype=np.uint8), "zp")
        nodes = [
            helper.make_node("Relu", ["images"], ["pre"], name="relu0"),
            helper.make_node("QuantizeLinear", ["pre", "s", "zp"], ["pre_q"], name="q0"),
            helper.make_node("DequantizeLinear", ["pre_q", "s", "zp"], ["z_dq"], name="dq_z"),
            helper.make_node("DequantizeLinear", ["pre_q", "s", "zp"], ["a_dq"], name="dq_a"),
        ]
        m = helper.make_model(
            helper.make_graph(nodes, "dup_ord", [x], [y], initializer=[s, zp]),
            opset_imports=[helper.make_opsetid("", 13)],
        )
        m.ir_version = 8
        topo = _build_tensor_topology(m, transparent_qdq=True)
        qdq_info = _analyze_quant_qdq(m)
        pairs_fwd, diag_fwd = _match_tensors(["pre"], ["z_dq", "a_dq"], topo, topo, qdq_info, {"relu0": "pre"}, [], [])
        pairs_rev, diag_rev = _match_tensors(["pre"], ["a_dq", "z_dq"], topo, topo, qdq_info, {"relu0": "pre"}, [], [])
        self.assertEqual(pairs_fwd, pairs_rev)
        self.assertEqual(pairs_fwd[0][1], "a_dq")
        self.assertEqual(diag_fwd["unmapped_quant_tensors"], diag_rev["unmapped_quant_tensors"])

    def test_fused_or_missing_not_masked_when_branched_blocked(self) -> None:
        fp32_topo = {
            "producers": {"c1": "conv0", "r1": "relu0"},
            "consumers": {"c1": ["relu0"], "r1": []},
            "node_labels": {"conv0", "relu0"},
            "is_linear_chain": False,
            "branch_reasons": ["branch_ops:Concat"],
            "fan_out_gt1_tensors": 0,
            "fan_in_gt1_nodes": 0,
            "multi_output_nodes": 0,
            "branch_ops": ["Concat"],
        }
        q_topo = {
            "producers": {"q_r1": "conv0"},
            "consumers": {"q_r1": []},
            "node_labels": {"conv0"},
            "is_linear_chain": False,
            "branch_reasons": ["branch_ops:Concat"],
            "fan_out_gt1_tensors": 0,
            "fan_in_gt1_nodes": 0,
            "multi_output_nodes": 0,
            "branch_ops": ["Concat"],
        }
        qdq_info = {"dq_to_orig": {}, "dq_role": {}, "q_outputs": set(), "pre_q_to_dq_outs": {}}
        _, diag = _match_tensors(
            ["c1", "r1"],
            ["q_r1"],
            fp32_topo,
            q_topo,
            qdq_info,
            {"conv0": "c1", "relu0": "r1"},
            [],
            [],
        )
        # Force empty pairs_spec scenario with downstream already matched via direct unit check:
        # Here pairs_spec is empty so positional_fallback_blocked=True; unmapped have no matched downstream.
        self.assertTrue(diag["summary"]["positional_fallback_blocked"])
        self.assertTrue(all(u["reason"] == "branched_positional_blocked" for u in diag["unmapped_fp32_tensors"]))

    def test_concurrent_sensitivity_tmp_preserves_sibling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sibling = Path(tmp) / "_sensitivity_tmp" / "sibling_job"
            sibling.mkdir(parents=True)
            marker = sibling / "keep.txt"
            marker.write_text("alive", encoding="utf-8")
            batch = {"images": np.random.default_rng(0).random((1, 3, 64, 64), dtype=np.float32)}
            analyze_layer_sensitivity(
                MODELS_DIR / "smoke_conv.onnx",
                RUNS_DIR / "smoke" / "model_int8.onnx",
                [batch],
                tmp,
            )
            self.assertTrue(marker.exists())
            # Removing sibling leaves parent cleanup standard for isolated jobs.

    def test_chunked_output_matches_single_pass(self) -> None:
        batch = {"images": np.random.default_rng(3).random((1, 3, 64, 64), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            rows_single, d_single = analyze_layer_sensitivity(
                MODELS_DIR / "chain_conv.onnx",
                RUNS_DIR / "chain" / "model_int8.onnx",
                [batch],
                tmp,
                output_chunk_size=0,
            )
            rows_chunk, d_chunk = analyze_layer_sensitivity(
                MODELS_DIR / "chain_conv.onnx",
                RUNS_DIR / "chain" / "model_int8.onnx",
                [batch],
                tmp,
                output_chunk_size=1,
            )
            self.assertEqual(rows_single, rows_chunk)
            self.assertEqual(d_single["summary"]["output_chunk_size"], 0)
            self.assertEqual(d_chunk["summary"]["output_chunk_size"], 1)

    def test_single_onnx_load_reuse(self) -> None:
        fp32 = onnx.load(str(MODELS_DIR / "chain_conv.onnx"))
        quant = onnx.load(str(RUNS_DIR / "chain" / "model_int8.onnx"))
        batch = {"images": np.random.default_rng(4).random((1, 3, 64, 64), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("onnx.load", side_effect=AssertionError("should not call onnx.load")):
                analyze_onnx(MODELS_DIR / "chain_conv.onnx", model=fp32)
                detect_yolo_head_tail_nodes(MODELS_DIR / "chain_conv.onnx", fp32_model=fp32)
                build_mixed_precision_policy(MODELS_DIR / "chain_conv.onnx", [], fp32_model=fp32)
                rows, _ = analyze_layer_sensitivity(
                    MODELS_DIR / "chain_conv.onnx",
                    RUNS_DIR / "chain" / "model_int8.onnx",
                    [batch],
                    tmp,
                    fp32_model=fp32,
                    quant_model=quant,
                )
            self.assertTrue(rows)

    def test_hailo_worker_ipc_roundtrip(self) -> None:
        worker = REPO_ROOT / "scripts" / "hailo_compile_worker.py"
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "worker_result.json"
            res = compile_hef_via_hailo_venv(
                MODELS_DIR / "smoke_conv.onnx",
                Path(tmp) / "out.hef",
                hailo_python=sys.executable,
                worker_script=worker,
                json_out_path=json_out,
                timeout_s=30,
            )
            self.assertEqual(res["contract_version"], "1.0")
            self.assertEqual(res["status"], "error")
            self.assertEqual(res["error_stage"], "parse")
            self.assertIn("hailo_sdk_client", res["error_message"] or "")
            self.assertTrue(json_out.exists())


if __name__ == "__main__":
    unittest.main()
