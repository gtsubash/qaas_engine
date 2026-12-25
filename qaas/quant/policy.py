from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import onnx


def build_mixed_precision_policy(
    fp32_model_path: str | Path,
    sensitivity_rows: list[dict[str, Any]],
    top_k_exclude: int = 10,
) -> dict[str, Any]:
    """Maps high-drift output tensors back to their producing ONNX node names for exclusion."""
    model = onnx.load(str(fp32_model_path))
    real_node_names: set[str] = set()
    tensor_to_node: dict[str, str] = {}
    for node in model.graph.node:
        if node.name:
            real_node_names.add(node.name)
            for out_name in node.output:
                if out_name:
                    tensor_to_node[out_name] = node.name

    excluded_nodes: list[str] = []
    seen: set[str] = set()
    for row in sensitivity_rows:
        producer = row.get("producer_node")
        if producer in real_node_names:
            node_name = producer
        else:
            node_name = tensor_to_node.get(row["tensor"])
        if node_name and node_name not in seen:
            seen.add(node_name)
            excluded_nodes.append(node_name)
        if len(excluded_nodes) >= top_k_exclude:
            break

    return {
        "policy_version": "0.1",
        "quant_format": "QDQ",
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "excluded_nodes": excluded_nodes,
        "top_sensitive_tensors": sensitivity_rows[:top_k_exclude],
    }


def save_policy(policy: dict[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    return path

