from __future__ import annotations

import logging
import shutil
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, shape_inference

logger = logging.getLogger(__name__)

QDQ_OPS = frozenset({"QuantizeLinear", "DequantizeLinear"})
ALWAYS_BRANCH_OPS = frozenset({"Concat", "Split", "Slice"})
DATA_MERGE_BRANCH_OPS = frozenset({"Add", "Sub"})
BRANCH_OPS = ALWAYS_BRANCH_OPS | DATA_MERGE_BRANCH_OPS
NUMERIC_TENSOR_TYPES = frozenset(
    {
        TensorProto.FLOAT,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
        TensorProto.DOUBLE,
        TensorProto.INT8,
        TensorProto.UINT8,
        TensorProto.INT16,
        TensorProto.UINT16,
        TensorProto.INT32,
        TensorProto.UINT32,
        TensorProto.INT64,
        TensorProto.UINT64,
    }
)


def _node_label(node: onnx.NodeProto, idx: int) -> str:
    return node.name or f"{node.op_type}_{idx}"


def _collect_known_types(model: onnx.ModelProto) -> dict[str, int]:
    known: dict[str, int] = {}
    for init in model.graph.initializer:
        if init.name and init.data_type:
            known[init.name] = init.data_type
    for container in (model.graph.input, model.graph.value_info, model.graph.output):
        for vi in container:
            elem_type = vi.type.tensor_type.elem_type
            if vi.name and elem_type:
                known[vi.name] = elem_type
    for node in model.graph.node:
        if node.op_type == "Constant" and node.output:
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type:
                    known[node.output[0]] = attr.t.data_type
                    break
    # DequantizeLinear outputs take the floating-point dtype of their scale tensor.
    for node in model.graph.node:
        if node.op_type == "DequantizeLinear" and len(node.input) >= 2 and node.output:
            scale_type = known.get(node.input[1])
            out_name = node.output[0]
            if out_name and scale_type in NUMERIC_TENSOR_TYPES and out_name not in known:
                known[out_name] = scale_type
    return known


def _build_tensor_topology(
    model: onnx.ModelProto,
    *,
    transparent_qdq: bool = False,
) -> dict[str, Any]:
    """Maps tensors to canonical producer/consumer node labels and classifies linearity."""
    graph = model.graph
    initializers = {init.name for init in graph.initializer if init.name}
    constant_outputs = {
        out
        for node in graph.node
        if node.op_type == "Constant"
        for out in node.output
        if out
    }
    non_data_tensors = initializers | constant_outputs
    data_inputs = [inp.name for inp in graph.input if inp.name and inp.name not in initializers]
    graph_outputs = [out.name for out in graph.output if out.name]

    raw_producers: dict[str, tuple[int, onnx.NodeProto]] = {}
    raw_consumers: dict[str, list[tuple[int, onnx.NodeProto]]] = defaultdict(list)
    node_labels: set[str] = set()
    compute_nodes: list[tuple[int, onnx.NodeProto]] = []
    branch_ops_seen: set[str] = set()
    multi_output_nodes: list[str] = []

    for idx, node in enumerate(graph.node):
        label = _node_label(node, idx)
        for out_name in node.output:
            if out_name:
                raw_producers[out_name] = (idx, node)
        for inp_name in node.input:
            if inp_name and inp_name not in non_data_tensors:
                raw_consumers[inp_name].append((idx, node))

        if node.op_type == "Constant":
            continue
        if transparent_qdq and node.op_type in QDQ_OPS:
            continue

        node_labels.add(label)
        compute_nodes.append((idx, node))
        if node.op_type in ALWAYS_BRANCH_OPS:
            branch_ops_seen.add(node.op_type)
        non_empty_outputs = [out for out in node.output if out]
        if len(non_empty_outputs) > 1:
            multi_output_nodes.append(label)

    def _trace_producer(tensor_name: str) -> str | None:
        visited: set[str] = set()
        curr = tensor_name
        while curr and curr not in visited:
            visited.add(curr)
            entry = raw_producers.get(curr)
            if entry is None:
                return None
            idx, node = entry
            if node.op_type == "Constant":
                return None
            if transparent_qdq and node.op_type in QDQ_OPS:
                if not node.input:
                    return None
                curr = node.input[0]
                continue
            return _node_label(node, idx)
        return None

    def _trace_consumers(tensor_name: str) -> list[str]:
        found: list[str] = []
        seen_labels: set[str] = set()
        visited_tensors: set[str] = set()
        queue: deque[str] = deque([tensor_name])
        while queue:
            curr = queue.popleft()
            if curr in visited_tensors:
                continue
            visited_tensors.add(curr)
            for idx, node in raw_consumers.get(curr, []):
                if node.op_type == "Constant":
                    continue
                if transparent_qdq and node.op_type in QDQ_OPS:
                    for out_name in node.output:
                        if out_name and out_name not in visited_tensors:
                            queue.append(out_name)
                    continue
                label = _node_label(node, idx)
                if label not in seen_labels:
                    seen_labels.add(label)
                    found.append(label)
        return found

    all_tensors: set[str] = set(raw_producers.keys()) | set(raw_consumers.keys()) | set(data_inputs) | set(graph_outputs)
    producers: dict[str, str | None] = {}
    consumers: dict[str, list[str]] = {}
    for tensor_name in all_tensors:
        producers[tensor_name] = _trace_producer(tensor_name)
        consumers[tensor_name] = _trace_consumers(tensor_name)

    def _trace_origin_tensor(tensor_name: str) -> str:
        visited: set[str] = set()
        curr = tensor_name
        while curr and curr not in visited:
            visited.add(curr)
            entry = raw_producers.get(curr)
            if entry is None:
                return curr
            _, node = entry
            if transparent_qdq and node.op_type in QDQ_OPS and node.input:
                curr = node.input[0]
                continue
            return curr
        return curr

    origin_consumers: dict[str, set[str]] = defaultdict(set)
    for tensor_name in sorted(all_tensors):
        if tensor_name in non_data_tensors:
            continue
        origin = _trace_origin_tensor(tensor_name) if transparent_qdq else tensor_name
        if origin in non_data_tensors:
            continue
        origin_consumers[origin].update(consumers.get(tensor_name, []))
    fan_out_gt1_tensors: list[str] = sorted(
        origin for origin, c_set in origin_consumers.items() if len(c_set) > 1
    )

    def _is_non_data_input(tensor_name: str) -> bool:
        if tensor_name in non_data_tensors:
            return True
        if not transparent_qdq:
            return False
        visited: set[str] = set()
        curr = tensor_name
        while curr and curr not in visited:
            visited.add(curr)
            if curr in non_data_tensors:
                return True
            entry = raw_producers.get(curr)
            if entry is None:
                return False
            _, node = entry
            if node.op_type in QDQ_OPS and node.input:
                curr = node.input[0]
                continue
            return node.op_type == "Constant"
        return False

    fan_in_gt1_nodes: list[str] = []
    for idx, node in compute_nodes:
        data_in_count = sum(
            1 for inp in node.input if inp and not _is_non_data_input(inp)
        )
        if data_in_count > 1:
            fan_in_gt1_nodes.append(_node_label(node, idx))
            if node.op_type in DATA_MERGE_BRANCH_OPS:
                branch_ops_seen.add(node.op_type)

    branch_reasons: list[str] = []
    if len(data_inputs) != 1:
        branch_reasons.append(f"graph_inputs:{len(data_inputs)}")
    if len(graph_outputs) != 1:
        branch_reasons.append(f"graph_outputs:{len(graph_outputs)}")
    if fan_out_gt1_tensors:
        branch_reasons.append(f"fan_out_gt1:{len(fan_out_gt1_tensors)}")
    if fan_in_gt1_nodes:
        branch_reasons.append(f"fan_in_gt1:{len(fan_in_gt1_nodes)}")
    if multi_output_nodes:
        branch_reasons.append(f"multi_output:{len(multi_output_nodes)}")
    if branch_ops_seen:
        branch_reasons.append(f"branch_ops:{','.join(sorted(branch_ops_seen))}")

    is_linear_chain = not branch_reasons
    return {
        "producers": producers,
        "consumers": consumers,
        "node_labels": node_labels,
        "constant_outputs": constant_outputs,
        "initializers": initializers,
        "data_inputs": data_inputs,
        "graph_outputs": graph_outputs,
        "is_linear_chain": is_linear_chain,
        "branch_reasons": branch_reasons,
        "fan_out_gt1_tensors": len(fan_out_gt1_tensors),
        "fan_in_gt1_nodes": len(fan_in_gt1_nodes),
        "multi_output_nodes": len(multi_output_nodes),
        "branch_ops": sorted(branch_ops_seen),
    }


def _topology_summary(topo: dict[str, Any]) -> dict[str, Any]:
    return {
        "is_linear_chain": topo["is_linear_chain"],
        "branch_reasons": topo["branch_reasons"],
        "fan_out_gt1_tensors": topo["fan_out_gt1_tensors"],
        "fan_in_gt1_nodes": topo["fan_in_gt1_nodes"],
        "multi_output_nodes": topo["multi_output_nodes"],
        "branch_ops": topo["branch_ops"],
    }


def _analyze_quant_qdq(quant_model: onnx.ModelProto) -> dict[str, Any]:
    """Classifies QDQ nodes/tensors and traces DequantizeLinear outputs back to originals."""
    graph = quant_model.graph
    initializers = {init.name for init in graph.initializer if init.name}
    constant_outputs = {
        out
        for node in graph.node
        if node.op_type == "Constant"
        for out in node.output
        if out
    }
    param_tensors = initializers | constant_outputs
    data_inputs = {inp.name for inp in graph.input if inp.name and inp.name not in initializers}
    graph_outputs = {out.name for out in graph.output if out.name}

    qdq_input_by_out: dict[str, str] = {}
    q_input_by_out: dict[str, str] = {}
    q_outputs: set[str] = set()
    for node in graph.node:
        if node.op_type in QDQ_OPS and node.input and node.output and node.output[0]:
            qdq_input_by_out[node.output[0]] = node.input[0]
        if node.op_type == "QuantizeLinear" and node.input and node.output and node.output[0]:
            q_input_by_out[node.output[0]] = node.input[0]
            q_outputs.add(node.output[0])

    def _trace_qdq_origin(tensor_name: str) -> str:
        visited: set[str] = set()
        curr = tensor_name
        while curr in qdq_input_by_out and curr not in visited:
            visited.add(curr)
            curr = qdq_input_by_out[curr]
        return curr

    dq_to_orig: dict[str, str] = {}
    dq_role: dict[str, str] = {}
    pre_q_to_dq_outs: dict[str, list[str]] = defaultdict(list)

    for node in graph.node:
        if node.op_type != "DequantizeLinear" or not node.input or not node.output:
            continue
        dq_out = node.output[0]
        if not dq_out:
            continue
        dq_in = node.input[0]
        orig_tensor = _trace_qdq_origin(dq_in)
        dq_to_orig[dq_out] = orig_tensor

        if orig_tensor in param_tensors:
            dq_role[dq_out] = "weight_dq"
        elif orig_tensor in data_inputs:
            dq_role[dq_out] = "graph_input_dq"
        elif dq_out in graph_outputs:
            dq_role[dq_out] = "graph_output_dq"
        else:
            dq_role[dq_out] = "activation_dq"

        if dq_in in q_input_by_out and orig_tensor:
            pre_q_to_dq_outs[orig_tensor].append(dq_out)

    return {
        "dq_to_orig": dq_to_orig,
        "dq_role": dq_role,
        "q_outputs": q_outputs,
        "pre_q_to_dq_outs": dict(pre_q_to_dq_outs),
    }


def _augment_model_with_outputs(
    model: onnx.ModelProto,
    augmented_path: Path,
    *,
    skip_ops: frozenset[str] = frozenset({"Constant"}),
) -> tuple[list[str], list[str]]:
    """Adds numeric intermediate outputs to a copy of model and keeps existing graph outputs."""
    model_copy = onnx.ModelProto()
    model_copy.CopyFrom(model)
    try:
        inferred = shape_inference.infer_shapes(model_copy)
    except Exception:
        inferred = model_copy

    known_types = _collect_known_types(inferred)
    existing_outputs = {out.name for out in inferred.graph.output if out.name}
    candidate_outputs: list[str] = [out.name for out in inferred.graph.output if out.name]
    seen_candidates: set[str] = set(candidate_outputs)
    augmentation_skipped: list[str] = []

    for node in inferred.graph.node:
        if node.op_type in skip_ops:
            continue
        for out_name in node.output:
            if not out_name or out_name in seen_candidates:
                continue
            elem_type = known_types.get(out_name)
            if elem_type not in NUMERIC_TENSOR_TYPES:
                augmentation_skipped.append(out_name)
                continue
            val_info = helper.make_tensor_value_info(out_name, elem_type, None)
            inferred.graph.output.append(val_info)
            existing_outputs.add(out_name)
            candidate_outputs.append(out_name)
            seen_candidates.add(out_name)

    onnx.save(inferred, str(augmented_path))
    return candidate_outputs, augmentation_skipped


def _build_node_output_map(model: onnx.ModelProto) -> dict[str, str]:
    """Maps a canonical node label -> representative output tensor name."""
    mapping: dict[str, str] = {}
    for idx, node in enumerate(model.graph.node):
        if node.op_type in QDQ_OPS or node.op_type == "Constant":
            continue
        key = _node_label(node, idx)
        for out_name in node.output:
            if out_name:
                mapping[key] = out_name
                break
    return mapping


def _pair_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Computes cosine_drift, mse, nmse, and sqnr_db in a single float64 pass."""
    va = a.reshape(-1).astype(np.float64)
    vb = b.reshape(-1).astype(np.float64)
    diff = va - vb
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        mse = 0.0
    var_a = float(np.var(va))
    power_a = float(np.mean(va * va))
    nmse = 0.0 if mse == 0.0 else float(mse / (var_a + 1e-12))
    sqnr_db = 100.0 if mse == 0.0 else float(10.0 * np.log10((power_a + 1e-12) / (mse + 1e-12)))

    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 and norm_b == 0.0:
        cos = 1.0
    elif norm_a == 0.0 or norm_b == 0.0:
        cos = 0.0
    else:
        cos = float(np.dot(va, vb) / (norm_a * norm_b))
        cos = min(1.0, max(-1.0, cos))
    drift = 0.0 if (1.0 - cos) == 0.0 else float(1.0 - cos)
    return {
        "cosine_drift": drift,
        "mse": mse,
        "nmse": nmse,
        "sqnr_db": sqnr_db,
    }


def _pair_drift_metrics(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Computes (cosine_drift, mse) in a single float64 pass with zero-norm guards."""
    m = _pair_metrics(a, b)
    return m["cosine_drift"], m["mse"]


def _ranking_sort_key(metrics: dict[str, float], ranking_metric: str) -> tuple[float, float]:
    metric = ranking_metric.lower()
    if metric == "mse":
        return (metrics["mse"], metrics["cosine_drift"])
    if metric == "nmse":
        return (metrics["nmse"], metrics["mse"])
    if metric == "sqnr":
        return (-metrics["sqnr_db"], metrics["nmse"])
    return (metrics["cosine_drift"], metrics["mse"])


def _is_fused_or_missing(
    tensor_name: str,
    fp32_topo: dict[str, Any],
    fp32_node_outputs: dict[str, str],
    quant_node_labels: set[str],
    used_fp32: set[str],
) -> bool:
    """Returns True if tensor's FP32 consumer is absent from quant graph while downstream matched."""
    visited_nodes: set[str] = set()
    queue: deque[str] = deque(fp32_topo["consumers"].get(tensor_name, []))
    while queue:
        consumer = queue.popleft()
        if consumer in visited_nodes:
            continue
        visited_nodes.add(consumer)
        if consumer in quant_node_labels:
            continue
        out_tensor = fp32_node_outputs.get(consumer)
        if not out_tensor:
            continue
        if out_tensor in used_fp32:
            return True
        for nxt in fp32_topo["consumers"].get(out_tensor, []):
            if nxt not in visited_nodes:
                queue.append(nxt)
    return False


def _unmapped_entry(
    tensor_name: str,
    topo: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    return {
        "tensor": tensor_name,
        "producer_node": topo["producers"].get(tensor_name),
        "consumer_nodes": topo["consumers"].get(tensor_name, []),
        "reason": reason,
    }


def _match_tensors(
    fp32_out_names: list[str],
    quant_out_names: list[str],
    fp32_topo: dict[str, Any],
    quant_topo: dict[str, Any],
    qdq_info: dict[str, Any],
    fp32_node_outputs: dict[str, str],
    fp32_aug_skipped: list[str],
    quant_aug_skipped: list[str],
) -> tuple[list[tuple[str, str, str]], dict[str, Any]]:
    fp32_set = set(fp32_out_names)
    dq_to_orig: dict[str, str] = qdq_info["dq_to_orig"]
    dq_role: dict[str, str] = qdq_info["dq_role"]
    q_outputs: set[str] = qdq_info["q_outputs"]
    pre_q_to_dq_outs: dict[str, list[str]] = qdq_info["pre_q_to_dq_outs"]

    non_activation_roles = {"weight_dq", "graph_input_dq"}
    weight_dq = sorted(t for t, r in dq_role.items() if r == "weight_dq")
    graph_input_dq = sorted(t for t, r in dq_role.items() if r == "graph_input_dq")
    q_output_list = sorted(q_outputs)

    pairs_spec: list[tuple[str, str, str]] = []
    used_fp32: set[str] = set()
    used_quant: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    duplicate_quant: dict[str, str] = {}

    def _has_active_dq_trace(tensor_name: str) -> bool:
        return any(
            dq_role.get(dq_out) in {"activation_dq", "graph_output_dq"}
            for dq_out in pre_q_to_dq_outs.get(tensor_name, [])
        )

    # 1. Exact tensor-name match (defer pre-Q tensors that have a post-QDQ activation DQ output).
    for q_name in quant_out_names:
        if q_name in q_outputs or dq_role.get(q_name) in non_activation_roles:
            continue
        if q_name in fp32_set and not _has_active_dq_trace(q_name):
            pair_key = (q_name, q_name)
            if pair_key in seen_pairs:
                continue
            if q_name in used_fp32:
                duplicate_quant[q_name] = "duplicate_target"
                continue
            pairs_spec.append((q_name, q_name, "exact"))
            seen_pairs.add(pair_key)
            used_fp32.add(q_name)
            used_quant.add(q_name)

    # 2. DequantizeLinear -> original FP32 tensor match (post-QDQ activations & outputs).
    # Sort deterministically so `duplicate_target` tie-breaking never depends on output ordering.
    dq_candidates = sorted(
        (
            q_name
            for q_name in quant_out_names
            if q_name not in used_quant
            and q_name not in q_outputs
            and dq_role.get(q_name) in {"activation_dq", "graph_output_dq"}
        ),
        key=lambda q: (0 if dq_role.get(q) == "graph_output_dq" else 1, q),
    )
    for q_name in dq_candidates:
        mapped = dq_to_orig.get(q_name)
        if not mapped or mapped not in fp32_set:
            continue
        pair_key = (mapped, q_name)
        if pair_key in seen_pairs:
            continue
        if mapped in used_fp32:
            duplicate_quant[q_name] = "duplicate_target"
            continue
        pairs_spec.append((mapped, q_name, "dq_trace"))
        seen_pairs.add(pair_key)
        used_fp32.add(mapped)
        used_quant.add(q_name)

    # Classify pre-Q inputs whose corresponding DQ output matched.
    pre_q_matched: list[str] = []
    pre_q_matched_set: set[str] = set()
    for orig_t, dq_outs in pre_q_to_dq_outs.items():
        if any(dq_out in used_quant for dq_out in dq_outs):
            if orig_t not in used_quant and orig_t not in pre_q_matched_set:
                pre_q_matched.append(orig_t)
                pre_q_matched_set.add(orig_t)

    # 3. Positional fallback ONLY for verified linear chains on both graphs.
    positional_fallback_used = False
    positional_fallback_blocked = False
    if not pairs_spec and fp32_node_outputs:
        both_linear = fp32_topo["is_linear_chain"] and quant_topo["is_linear_chain"]
        if both_linear:
            fp32_list = [t for t in fp32_node_outputs.values() if t in fp32_set]
            quant_float_like = [
                q
                for q in quant_out_names
                if q not in used_quant
                and q not in q_outputs
                and q not in pre_q_matched_set
                and dq_role.get(q) not in non_activation_roles
                and q not in pre_q_to_dq_outs
                and not q.endswith("_QuantizeLinear_Input")
            ]
            for f_name, q_name in zip(fp32_list, quant_float_like):
                pairs_spec.append((f_name, q_name, "linear_positional"))
                seen_pairs.add((f_name, q_name))
                used_fp32.add(f_name)
                used_quant.add(q_name)
            positional_fallback_used = bool(pairs_spec)
        else:
            positional_fallback_blocked = True
            logger.warning(
                "Skipping positional fallback on non-linear graph (fp32_reasons=%s, quant_reasons=%s).",
                fp32_topo["branch_reasons"],
                quant_topo["branch_reasons"],
            )

    # Build unmapped FP32 & quant tensor lists.
    unmapped_fp32: list[dict[str, Any]] = []
    for f_name in fp32_out_names:
        if f_name in used_fp32:
            continue
        if _is_fused_or_missing(
            f_name, fp32_topo, fp32_node_outputs, quant_topo["node_labels"], used_fp32
        ):
            reason = "fused_or_missing"
        elif positional_fallback_blocked:
            reason = "branched_positional_blocked"
        else:
            reason = "no_match"
        unmapped_fp32.append(_unmapped_entry(f_name, fp32_topo, reason))

    for f_name in fp32_aug_skipped:
        unmapped_fp32.append(_unmapped_entry(f_name, fp32_topo, "non_numeric_or_unknown_type"))

    ignored_quant_set = set(weight_dq) | set(graph_input_dq) | q_outputs | pre_q_matched_set
    unmapped_quant: list[dict[str, Any]] = []
    for q_name in quant_out_names:
        if q_name in used_quant or q_name in ignored_quant_set:
            continue
        if q_name in duplicate_quant:
            reason = duplicate_quant[q_name]
        elif positional_fallback_blocked:
            reason = "branched_positional_blocked"
        else:
            reason = "no_match"
        unmapped_quant.append(_unmapped_entry(q_name, quant_topo, reason))

    for q_name in quant_aug_skipped:
        if q_name in ignored_quant_set:
            continue
        unmapped_quant.append(_unmapped_entry(q_name, quant_topo, "non_numeric_or_unknown_type"))

    diagnostics: dict[str, Any] = {
        "topology": {
            "fp32": _topology_summary(fp32_topo),
            "quant_stripped": _topology_summary(quant_topo),
        },
        "summary": {
            "matched_pairs": len(pairs_spec),
            "scored_tensors": 0,
            "unmapped_fp32_count": len(unmapped_fp32),
            "unmapped_quant_count": len(unmapped_quant),
            "skipped_pair_count": 0,
            "partial_batch_issue_count": 0,
            "positional_fallback_used": positional_fallback_used,
            "positional_fallback_blocked": positional_fallback_blocked,
        },
        "unmapped_fp32_tensors": unmapped_fp32,
        "unmapped_quant_tensors": unmapped_quant,
        "skipped_pairs": [],
        "partial_batch_issues": [],
        "ignored_tensors": {
            "weight_dq": weight_dq,
            "graph_input_dq": graph_input_dq,
            "q_output": q_output_list,
            "pre_q_matched": sorted(pre_q_matched),
            "augmentation_skipped": sorted(set(fp32_aug_skipped) | set(quant_aug_skipped)),
        },
    }
    return pairs_spec, diagnostics


def analyze_layer_sensitivity(
    fp32_model_path: str | Path,
    quant_model_path: str | Path,
    batches: list[dict[str, np.ndarray]],
    work_dir: str | Path,
    *,
    max_probe_batches: int = 8,
    ranking_metric: str = "cosine",
    output_chunk_size: int = 0,
    fp32_model: onnx.ModelProto | None = None,
    quant_model: onnx.ModelProto | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scores per-tensor drift and returns `(ranked_rows, diagnostics)` with node mappings."""
    if max_probe_batches < 1:
        raise ValueError(f"max_probe_batches must be >= 1, got {max_probe_batches}")
    if output_chunk_size < 0:
        raise ValueError(f"output_chunk_size must be >= 0, got {output_chunk_size}")
    metric_key = ranking_metric.lower()
    if metric_key not in {"cosine", "mse", "nmse", "sqnr"}:
        raise ValueError(
            f"Unsupported ranking_metric '{ranking_metric}'. Choose from: cosine, mse, nmse, sqnr."
        )
    fp32_path = Path(fp32_model_path)
    quant_path = Path(quant_model_path)

    if fp32_model is None:
        fp32_model = onnx.load(str(fp32_path))
    if quant_model is None:
        quant_model = onnx.load(str(quant_path))

    fp32_topo = _build_tensor_topology(fp32_model, transparent_qdq=False)
    quant_topo = _build_tensor_topology(quant_model, transparent_qdq=True)
    qdq_info = _analyze_quant_qdq(quant_model)
    fp32_node_outputs = _build_node_output_map(fp32_model)

    if not batches:
        empty_fp32 = list(dict.fromkeys(fp32_node_outputs.values()))
        _, diagnostics = _match_tensors(
            empty_fp32,
            [],
            fp32_topo,
            quant_topo,
            qdq_info,
            fp32_node_outputs,
            [],
            [],
        )
        return [], diagnostics

    tmp_root = Path(work_dir) / "_sensitivity_tmp"
    tmp_dir = tmp_root / uuid.uuid4().hex
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        fp32_aug = tmp_dir / "fp32_aug.onnx"
        quant_aug = tmp_dir / "quant_aug.onnx"

        fp32_candidates, fp32_aug_skipped = _augment_model_with_outputs(fp32_model, fp32_aug)
        quant_candidates, quant_aug_skipped = _augment_model_with_outputs(
            quant_model,
            quant_aug,
            skip_ops=frozenset({"Constant", "QuantizeLinear"}),
        )

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

        fp32_sess = ort.InferenceSession(
            str(fp32_aug), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        quant_sess = ort.InferenceSession(
            str(quant_aug), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )

        fp32_candidate_set = set(fp32_candidates)
        quant_candidate_set = set(quant_candidates)
        fp32_out_names = [o.name for o in fp32_sess.get_outputs() if o.name in fp32_candidate_set]
        quant_out_names = [o.name for o in quant_sess.get_outputs() if o.name in quant_candidate_set]

        pairs_spec, diagnostics = _match_tensors(
            fp32_out_names,
            quant_out_names,
            fp32_topo,
            quant_topo,
            qdq_info,
            fp32_node_outputs,
            fp32_aug_skipped,
            quant_aug_skipped,
        )

        needed_fp32 = sorted({f for f, _, _ in pairs_spec})
        needed_quant = sorted({q for _, q, _ in pairs_spec})
        if not needed_fp32 or not needed_quant:
            return [], diagnostics

        fp32_input_names = {i.name for i in fp32_sess.get_inputs()}
        quant_input_names = {i.name for i in quant_sess.get_inputs()}

        accum: dict[tuple[str, str, str], list[dict[str, float]]] = {
            pair: [] for pair in pairs_spec
        }
        pair_issues: dict[tuple[str, str, str], list[tuple[int, str]]] = defaultdict(list)
        probe_batches = batches[: min(len(batches), max_probe_batches)]
        total_probe_batches = len(probe_batches)

        pair_chunks = (
            [pairs_spec[i : i + output_chunk_size] for i in range(0, len(pairs_spec), output_chunk_size)]
            if output_chunk_size > 0
            else [pairs_spec]
        )
        for batch_idx, feed in enumerate(probe_batches):
            fp32_feed = {k: v for k, v in feed.items() if k in fp32_input_names}
            quant_feed = {k: v for k, v in feed.items() if k in quant_input_names}
            for chunk in pair_chunks:
                chunk_fp32 = sorted({f for f, _, _ in chunk})
                chunk_quant = sorted({q for _, q, _ in chunk})
                fp32_vals = dict(zip(chunk_fp32, fp32_sess.run(chunk_fp32, fp32_feed)))
                quant_vals = dict(zip(chunk_quant, quant_sess.run(chunk_quant, quant_feed)))
                for pair in chunk:
                    f_name, q_name, _ = pair
                    a = fp32_vals[f_name]
                    b = quant_vals[q_name]
                    if a.shape != b.shape:
                        pair_issues[pair].append((batch_idx, "shape_mismatch"))
                        continue
                    if not (
                        np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number)
                    ):
                        pair_issues[pair].append((batch_idx, "dtype_mismatch"))
                        continue
                    metrics = _pair_metrics(a, b)
                    if not all(np.isfinite(v) for v in metrics.values()):
                        pair_issues[pair].append((batch_idx, "non_finite"))
                        continue
                    accum[pair].append(metrics)
                del fp32_vals, quant_vals

        raw_ranked: list[tuple[tuple[float, float], dict[str, Any]]] = []
        skipped_pairs: list[dict[str, Any]] = []
        partial_batch_issues: list[dict[str, Any]] = []
        for pair, samples in accum.items():
            f_name, q_name, match_source = pair
            issues = pair_issues.get(pair, [])
            first_reason = issues[0][1] if issues else "no_samples"
            if not samples:
                skipped_pairs.append(
                    {
                        "tensor": f_name,
                        "quant_tensor": q_name,
                        "match_source": match_source,
                        "reason": first_reason,
                    }
                )
                continue
            if issues:
                batch_indices = [idx for idx, _ in issues]
                partial_batch_issues.append(
                    {
                        "tensor": f_name,
                        "quant_tensor": q_name,
                        "match_source": match_source,
                        "reason": first_reason,
                        "batch_indices": batch_indices,
                        "valid_batch_count": len(samples),
                        "total_batch_count": total_probe_batches,
                    }
                )
                logger.warning(
                    "Partial batch failure for %s -> %s (%s on batches %s; scored %d/%d).",
                    f_name,
                    q_name,
                    first_reason,
                    batch_indices,
                    len(samples),
                    total_probe_batches,
                )
            mean_metrics = {
                k: (0.0 if float(np.mean([s[k] for s in samples])) == 0.0 else float(np.mean([s[k] for s in samples])))
                for k in ("cosine_drift", "mse", "nmse", "sqnr_db")
            }
            row = {
                "tensor": f_name,
                "cosine_drift": 0.0 if round(mean_metrics["cosine_drift"], 6) == 0.0 else round(mean_metrics["cosine_drift"], 6),
                "mse": 0.0 if round(mean_metrics["mse"], 6) == 0.0 else round(mean_metrics["mse"], 6),
                "nmse": 0.0 if round(mean_metrics["nmse"], 6) == 0.0 else round(mean_metrics["nmse"], 6),
                "sqnr_db": round(mean_metrics["sqnr_db"], 3),
                "quant_tensor": q_name,
                "match_source": match_source,
                "producer_node": fp32_topo["producers"].get(f_name),
                "consumer_nodes": fp32_topo["consumers"].get(f_name, []),
                "quant_producer_node": quant_topo["producers"].get(q_name),
                "quant_consumer_nodes": quant_topo["consumers"].get(q_name, []),
            }
            raw_ranked.append((_ranking_sort_key(mean_metrics, metric_key), row))

        raw_ranked.sort(key=lambda item: item[0], reverse=True)
        ranked = [item[1] for item in raw_ranked]
        diagnostics["skipped_pairs"] = skipped_pairs
        diagnostics["partial_batch_issues"] = partial_batch_issues
        diagnostics["summary"]["scored_tensors"] = len(ranked)
        diagnostics["summary"]["skipped_pair_count"] = len(skipped_pairs)
        diagnostics["summary"]["partial_batch_issue_count"] = len(partial_batch_issues)
        diagnostics["summary"]["ranking_metric"] = metric_key
        diagnostics["summary"]["output_chunk_size"] = output_chunk_size
        return ranked, diagnostics
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            tmp_root.rmdir()
        except OSError:
            pass


def compute_output_drift(
    fp32_model_path: str | Path,
    quant_model_path: str | Path,
    batches: list[dict[str, np.ndarray]],
    *,
    max_probe_batches: int = 8,
) -> dict[str, Any]:
    """Computes drift on graph outputs only, including box/class breakdown for YOLO-style outputs."""
    if max_probe_batches < 1:
        raise ValueError(f"max_probe_batches must be >= 1, got {max_probe_batches}")
    if not batches:
        return {"outputs": {}, "probe_batches": 0, "skipped": []}

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    fp32_sess = ort.InferenceSession(
        str(fp32_model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    quant_sess = ort.InferenceSession(
        str(quant_model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    fp32_outs = [o.name for o in fp32_sess.get_outputs()]
    quant_outs_set = {o.name for o in quant_sess.get_outputs()}
    shared = [name for name in fp32_outs if name in quant_outs_set]
    if not shared:
        return {"outputs": {}, "probe_batches": 0, "skipped": ["no_shared_output_names"]}

    fp32_in_names = {i.name for i in fp32_sess.get_inputs()}
    quant_in_names = {i.name for i in quant_sess.get_inputs()}
    probe_batches = batches[: min(len(batches), max_probe_batches)]

    accum: dict[str, list[dict[str, float]]] = {name: [] for name in shared}
    head_accum: dict[str, dict[str, list[dict[str, float]]]] = {
        name: {"box": [], "class": []} for name in shared
    }
    skipped: list[dict[str, Any]] = []
    for batch_idx, feed in enumerate(probe_batches):
        fp32_feed = {k: v for k, v in feed.items() if k in fp32_in_names}
        quant_feed = {k: v for k, v in feed.items() if k in quant_in_names}
        fp32_vals = dict(zip(shared, fp32_sess.run(shared, fp32_feed)))
        quant_vals = dict(zip(shared, quant_sess.run(shared, quant_feed)))
        for name in shared:
            a, b = fp32_vals[name], quant_vals[name]
            if a.shape != b.shape:
                skipped.append({"output": name, "batch_idx": batch_idx, "reason": "shape_mismatch"})
                continue
            if not (np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number)):
                skipped.append({"output": name, "batch_idx": batch_idx, "reason": "dtype_mismatch"})
                continue
            metrics = _pair_metrics(a, b)
            if not all(np.isfinite(v) for v in metrics.values()):
                skipped.append({"output": name, "batch_idx": batch_idx, "reason": "non_finite"})
                continue
            accum[name].append(metrics)
            # Separate YOLO-style (B, 4+C, N) detection heads into box vs class channels.
            if a.ndim == 3 and a.shape[1] > 4 and a.shape[2] >= a.shape[1]:
                box_m = _pair_metrics(a[:, :4, :], b[:, :4, :])
                cls_m = _pair_metrics(a[:, 4:, :], b[:, 4:, :])
                if all(np.isfinite(v) for v in box_m.values()) and all(np.isfinite(v) for v in cls_m.values()):
                    head_accum[name]["box"].append(box_m)
                    head_accum[name]["class"].append(cls_m)

    def _avg_metrics(samples: list[dict[str, float]]) -> dict[str, float]:
        return {
            "cosine_drift": round(float(np.mean([s["cosine_drift"] for s in samples])), 6),
            "mse": round(float(np.mean([s["mse"] for s in samples])), 6),
            "nmse": round(float(np.mean([s["nmse"] for s in samples])), 6),
            "sqnr_db": round(float(np.mean([s["sqnr_db"] for s in samples])), 3),
        }

    outputs: dict[str, dict[str, Any]] = {}
    for name, samples in accum.items():
        if not samples:
            continue
        entry: dict[str, Any] = _avg_metrics(samples)
        box_samples = head_accum[name]["box"]
        cls_samples = head_accum[name]["class"]
        if box_samples and cls_samples:
            box_avg = _avg_metrics(box_samples)
            cls_avg = _avg_metrics(cls_samples)
            raw_comp = 0.5 * float(np.mean([s["nmse"] for s in box_samples])) + 0.5 * float(
                np.mean([s["nmse"] for s in cls_samples])
            )
            entry["head_breakdown"] = {
                "box": box_avg,
                "class": cls_avg,
                "composite_score": round(raw_comp, 6),
            }
        else:
            entry["composite_score"] = entry["nmse"]
        outputs[name] = entry
    return {
        "outputs": outputs,
        "probe_batches": len(probe_batches),
        "skipped": skipped,
    }


def _output_composite_score(drift_result: dict[str, Any]) -> tuple[float, float]:
    """Extracts mean (composite_score, mse) across shared graph outputs."""
    outs = drift_result.get("outputs", {})
    if not outs:
        return (float("inf"), float("inf"))
    comps = []
    mses = []
    for entry in outs.values():
        if "head_breakdown" in entry:
            comps.append(float(entry["head_breakdown"]["composite_score"]))
        else:
            comps.append(float(entry.get("composite_score", entry.get("nmse", entry.get("mse", 0.0)))))
        mses.append(float(entry.get("mse", 0.0)))
    return (float(np.mean(comps)), float(np.mean(mses)))


def score_marginal_sensitivity(
    fp32_model_path: str | Path,
    candidate_nodes: list[str],
    batches: list[dict[str, np.ndarray]],
    work_dir: str | Path,
    *,
    base_excluded_nodes: list[str] | None = None,
    calibration_cache_path: str | Path | None = None,
    per_channel: bool = False,
    calibrate_method: Any = None,
    max_probe_batches: int = 4,
) -> list[dict[str, Any]]:
    """Stage-2 leave-1-out marginal sensitivity: ranks candidates by actual output drift reduction."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    from qaas.quant.calib import DictCalibrationDataReader

    if calibrate_method is None:
        calibrate_method = CalibrationMethod.MinMax
    if not candidate_nodes or not batches:
        return []

    base_excl = list(dict.fromkeys(base_excluded_nodes or []))
    tmp_dir = Path(work_dir) / "_marginal_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        cache_arg = str(calibration_cache_path) if calibration_cache_path else None
        base_path = tmp_dir / "base.onnx"
        quantize_static(
            model_input=str(fp32_model_path),
            model_output=str(base_path),
            calibration_data_reader=DictCalibrationDataReader(batches),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=per_channel,
            calibrate_method=calibrate_method,
            calibration_cache_path=cache_arg,
            nodes_to_exclude=base_excl,
        )
        base_drift = compute_output_drift(
            fp32_model_path, base_path, batches, max_probe_batches=max_probe_batches
        )
        base_comp, base_mse = _output_composite_score(base_drift)

        results: list[dict[str, Any]] = []
        for idx, node_name in enumerate(candidate_nodes):
            if node_name in base_excl:
                continue
            cand_path = tmp_dir / f"cand_{idx}.onnx"
            quantize_static(
                model_input=str(fp32_model_path),
                model_output=str(cand_path),
                calibration_data_reader=DictCalibrationDataReader(batches),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=per_channel,
                calibrate_method=calibrate_method,
                calibration_cache_path=cache_arg,
                nodes_to_exclude=base_excl + [node_name],
            )
            cand_drift = compute_output_drift(
                fp32_model_path, cand_path, batches, max_probe_batches=max_probe_batches
            )
            cand_comp, cand_mse = _output_composite_score(cand_drift)
            cand_path.unlink(missing_ok=True)
            results.append(
                {
                    "node": node_name,
                    "base_composite": round(base_comp, 6),
                    "candidate_composite": round(cand_comp, 6),
                    "delta_composite": round(base_comp - cand_comp, 6),
                    "base_mse": round(base_mse, 6),
                    "candidate_mse": round(cand_mse, 6),
                    "delta_mse": round(base_mse - cand_mse, 6),
                }
            )
        results.sort(key=lambda r: (r["delta_composite"], r["delta_mse"]), reverse=True)
        return results
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def score_layer_sensitivity(
    fp32_model_path: str | Path,
    quant_model_path: str | Path,
    batches: list[dict[str, np.ndarray]],
    work_dir: str | Path,
    *,
    max_probe_batches: int = 8,
    ranking_metric: str = "cosine",
    output_chunk_size: int = 0,
    fp32_model: onnx.ModelProto | None = None,
    quant_model: onnx.ModelProto | None = None,
) -> list[dict[str, Any]]:
    """Computes per-tensor cosine drift, MSE, NMSE, and SQNR between FP32 and quantized ONNX runs."""
    ranked, _ = analyze_layer_sensitivity(
        fp32_model_path,
        quant_model_path,
        batches,
        work_dir,
        max_probe_batches=max_probe_batches,
        ranking_metric=ranking_metric,
        output_chunk_size=output_chunk_size,
        fp32_model=fp32_model,
        quant_model=quant_model,
    )
    return ranked
