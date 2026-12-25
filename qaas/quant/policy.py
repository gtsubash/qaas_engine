from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import onnx


def build_mixed_precision_policy(
    fp32_model_path: str | Path,
    sensitivity_rows: list[dict[str, Any]],
    top_k_exclude: int = 10,
    *,
    prefer_quant_producer: bool = True,
    exclude_op_types: set[str] | None = None,
) -> dict[str, Any]:
    """Maps high-drift output tensors back to real FP32 ONNX node names for exclusion.

    By default, prefers `quant_producer_node` over `producer_node` when it is a real FP32 node
    name so fused activations (e.g., `relu_stem` fused into `conv_stem`) exclude the compute op
    instead of breaking fusion and leaving the heavy op quantized.
    """
    model = onnx.load(str(fp32_model_path))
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
    if top_k_exclude > 0:
        for row in sensitivity_rows:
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
            if len(excluded_nodes) >= top_k_exclude:
                break

    policy: dict[str, Any] = {
        "policy_version": "0.1",
        "quant_format": "QDQ",
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "exclusion_strategy": "quant_producer" if prefer_quant_producer else "fp32_producer",
        "excluded_nodes": excluded_nodes,
        "top_sensitive_tensors": sensitivity_rows[: max(top_k_exclude, 0)],
    }
    if exclude_op_types is not None:
        policy["excluded_op_filter"] = sorted(exclude_op_types)
    return policy


def save_policy(policy: dict[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    return path

