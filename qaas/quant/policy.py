from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import onnx

_HEAD_TAIL_OPS = frozenset(
    {"Concat", "Mul", "Div", "Sub", "Add", "Slice", "Reshape", "Transpose", "Softmax", "Sigmoid"}
)


def detect_yolo_head_tail_nodes(
    fp32_model_path: str | Path,
    *,
    fp32_model: onnx.ModelProto | None = None,
) -> list[str]:
    """Finds named post-Conv decode tail nodes (e.g., DFL/Concat/Mul_2/Sub_1/Sigmoid) generically.

    Walks backward from each graph output through decode ops and stops at `Conv` nodes
    (preserving vendor-agnostic head detection without hardcoded layer prefixes).
    """
    model = fp32_model if fp32_model is not None else onnx.load(str(fp32_model_path))
    producers: dict[str, onnx.NodeProto] = {}
    for node in model.graph.node:
        for out_name in node.output:
            if out_name:
                producers[out_name] = node

    queue: deque[onnx.NodeProto] = deque()
    for out in model.graph.output:
        node = producers.get(out.name)
        if node is not None and node.op_type in _HEAD_TAIL_OPS:
            queue.append(node)

    visited: set[str] = set()
    tail_nodes: list[str] = []
    while queue:
        node = queue.popleft()
        key = node.name or f"{node.op_type}:{','.join(node.output)}"
        if key in visited:
            continue
        visited.add(key)
        if node.op_type not in _HEAD_TAIL_OPS:
            continue
        if node.name:
            tail_nodes.append(node.name)
        for inp_name in node.input:
            pred = producers.get(inp_name)
            if pred is not None and pred.op_type in _HEAD_TAIL_OPS:
                queue.append(pred)

    return tail_nodes


def _sort_key_for_metric(row: dict[str, Any], ranking_metric: str) -> tuple[float, float]:
    metric = ranking_metric.lower()
    if metric == "mse":
        return (float(row.get("mse", 0.0)), float(row.get("cosine_drift", 0.0)))
    if metric == "nmse":
        return (float(row.get("nmse", row.get("mse", 0.0))), float(row.get("mse", 0.0)))
    if metric == "sqnr":
        # Lower SQNR (dB) means worse quantization error.
        return (-float(row.get("sqnr_db", 100.0)), float(row.get("nmse", 0.0)))
    return (float(row.get("cosine_drift", 0.0)), float(row.get("mse", 0.0)))


def build_mixed_precision_policy(
    fp32_model_path: str | Path,
    sensitivity_rows: list[dict[str, Any]],
    top_k_exclude: int = 10,
    *,
    prefer_quant_producer: bool = True,
    exclude_op_types: set[str] | None = None,
    ranking_metric: str = "cosine",
    min_mse: float = 0.0,
    extra_excluded_nodes: list[str] | None = None,
    fp32_model: onnx.ModelProto | None = None,
) -> dict[str, Any]:
    """Maps high-drift output tensors back to real FP32 ONNX node names for exclusion.

    By default, prefers `quant_producer_node` over `producer_node` when it is a real FP32 node
    name so fused activations (e.g., `relu_stem` fused into `conv_stem`) exclude the compute op
    instead of breaking fusion and leaving the heavy op quantized.
    """
    metric = ranking_metric.lower()
    if metric not in {"cosine", "mse", "nmse", "sqnr"}:
        raise ValueError(
            f"Unsupported ranking_metric '{ranking_metric}'. Choose from: cosine, mse, nmse, sqnr."
        )

    model = fp32_model if fp32_model is not None else onnx.load(str(fp32_model_path))
    real_node_names: set[str] = set()
    tensor_to_node: dict[str, str] = {}
    node_op_types: dict[str, str] = {}
    for node in model.graph.node:
        if node.name:
            real_node_names.add(node.name)
            node_op_types[node.name] = node.op_type
            for out_name in node.output:
                if out_name:
                    tensor_to_node[out_name] = node.name

    excluded_nodes: list[str] = []
    seen: set[str] = set()
    for node_name in extra_excluded_nodes or []:
        if node_name in real_node_names and node_name not in seen:
            seen.add(node_name)
            excluded_nodes.append(node_name)

    ordered_rows = sorted(
        sensitivity_rows, key=lambda r: _sort_key_for_metric(r, metric), reverse=True
    )
    eligible_rows = [r for r in ordered_rows if float(r.get("mse", 0.0)) >= min_mse]

    picked_rows: list[dict[str, Any]] = []
    if top_k_exclude > 0:
        for row in eligible_rows:
            quant_producer = row.get("quant_producer_node")
            fp32_producer = row.get("producer_node")
            if prefer_quant_producer and quant_producer in real_node_names:
                node_name = quant_producer
            elif fp32_producer in real_node_names:
                node_name = fp32_producer
            else:
                node_name = tensor_to_node.get(row["tensor"])

            if not node_name or node_name in seen:
                continue
            if exclude_op_types is not None and node_op_types.get(node_name) not in exclude_op_types:
                continue
            seen.add(node_name)
            excluded_nodes.append(node_name)
            picked_rows.append(row)
            if len(picked_rows) >= top_k_exclude:
                break

    policy: dict[str, Any] = {
        "policy_version": "0.2",
        "quant_format": "QDQ",
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "exclusion_strategy": "quant_producer" if prefer_quant_producer else "fp32_producer",
        "ranking_metric": metric,
        "min_mse": min_mse,
        "excluded_nodes": excluded_nodes,
        "top_sensitive_tensors": picked_rows if top_k_exclude > 0 else [],
    }
    if exclude_op_types is not None:
        policy["excluded_op_filter"] = sorted(exclude_op_types)
    if extra_excluded_nodes:
        policy["extra_excluded_nodes"] = [n for n in extra_excluded_nodes if n in real_node_names]
    return policy


def save_policy(policy: dict[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    return path

