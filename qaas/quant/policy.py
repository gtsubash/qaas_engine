from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper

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


def detect_weight_bias_outliers(
    fp32_model_path: str | Path,
    *,
    fp32_model: onnx.ModelProto | None = None,
    bias_ratio_threshold: float = 1000.0,
    channel_range_threshold: float = 1000.0,
) -> list[dict[str, Any]]:
    """Detects Conv/Gemm layers with extreme per-channel weight-range or bias/weight-scale ratios.

    Mirrors ORT's internal bias-scale adjustment heuristic that catches dead-channel weights
    (e.g., `model.10.m.0.attn.qkv.conv` on YOLO11n with ratio ~5.8e10).
    """
    model = fp32_model if fp32_model is not None else onnx.load(str(fp32_model_path))
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer if i.name}

    flagged: list[dict[str, Any]] = []
    for node in model.graph.node:
        if node.op_type not in {"Conv", "Gemm"} or not node.name or len(node.input) < 2:
            continue
        w = inits.get(node.input[1])
        if w is None or not np.issubdtype(w.dtype, np.floating) or w.ndim < 2:
            continue
        w_abs = np.abs(w.astype(np.float64))
        axes = tuple(range(1, w_abs.ndim))
        ch_max = np.max(w_abs, axis=axes)
        nonzero = ch_max[ch_max > 0.0]
        if nonzero.size == 0:
            continue
        max_ch = float(np.max(nonzero))
        min_ch = float(np.min(nonzero))
        ch_range_ratio = max_ch / (min_ch + 1e-18)

        bias_scale_ratio = 0.0
        if len(node.input) >= 3:
            b = inits.get(node.input[2])
            if b is not None and np.issubdtype(b.dtype, np.floating) and b.shape == ch_max.shape:
                b_abs = np.abs(b.astype(np.float64))
                valid = ch_max > 0.0
                if np.any(valid):
                    bias_scale_ratio = float(
                        np.max(b_abs[valid] / ((ch_max[valid] / 127.0) + 1e-18))
                    )

        if bias_scale_ratio >= bias_ratio_threshold or ch_range_ratio >= channel_range_threshold:
            flagged.append(
                {
                    "node": node.name,
                    "op_type": node.op_type,
                    "bias_scale_ratio": round(bias_scale_ratio, 3),
                    "channel_range_ratio": round(ch_range_ratio, 3),
                    "min_channel_weight_max": min_ch,
                    "max_channel_weight_max": max_ch,
                }
            )
    flagged.sort(
        key=lambda r: (r["bias_scale_ratio"], r["channel_range_ratio"]),
        reverse=True,
    )
    return flagged


def build_semantic_candidate_groups(
    fp32_model_path: str | Path,
    sensitivity_rows: list[dict[str, Any]],
    *,
    fp32_model: onnx.ModelProto | None = None,
    base_excluded_nodes: list[str] | None = None,
    outlier_nodes: list[dict[str, Any]] | None = None,
    ranking_metric: str = "nmse",
    max_groups: int = 8,
) -> list[dict[str, Any]]:
    """Builds coherent block-level exclusion groups (outliers, class head, attention, SiLU triplets)."""
    model = fp32_model if fp32_model is not None else onnx.load(str(fp32_model_path))
    base_set = set(base_excluded_nodes or [])

    node_by_name: dict[str, onnx.NodeProto] = {}
    producer_by_tensor: dict[str, onnx.NodeProto] = {}
    for node in model.graph.node:
        if node.name:
            node_by_name[node.name] = node
        for out_name in node.output:
            if out_name:
                producer_by_tensor[out_name] = node

    groups: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, ...]] = set()

    def _add_group(name: str, nodes: list[str], source: str) -> None:
        filtered = [n for n in dict.fromkeys(nodes) if n in node_by_name and n not in base_set]
        if not filtered:
            return
        sig = tuple(sorted(filtered))
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        groups.append({"name": name, "nodes": filtered, "source": source})

    # 1. Top weight/bias scale outliers (single node + immediate SiLU partner if present).
    outliers = (
        outlier_nodes
        if outlier_nodes is not None
        else detect_weight_bias_outliers(fp32_model_path, fp32_model=model)
    )
    if outliers:
        top_out = outliers[0]["node"]
        _add_group(f"outlier:{top_out}", [top_out], "weight_bias_outlier")

    # 2. Semantic architectural blocks: classification head (`cv3`) and attention (`attn`) blocks.
    cv3_convs = [
        n.name
        for n in model.graph.node
        if n.name and "/cv3" in n.name and n.op_type == "Conv"
    ]
    if cv3_convs:
        _add_group("block:cls_head_cv3_convs", cv3_convs, "semantic_block")
    cv3_all = [n.name for n in model.graph.node if n.name and "/cv3" in n.name]
    if cv3_all:
        _add_group("block:cls_head_cv3_all", cv3_all, "semantic_block")

    attn_by_prefix: dict[str, list[str]] = defaultdict(list)
    for n in model.graph.node:
        if n.name and "/attn/" in n.name:
            prefix = n.name.split("/attn/", 1)[0] + "/attn"
            attn_by_prefix[prefix].append(n.name)
    for prefix, nodes in sorted(attn_by_prefix.items()):
        _add_group(f"block:{prefix}", nodes, "semantic_block")

    # 3. Remaining top sensitivity rows expanded to SiLU triplets (Conv -> Sigmoid -> Mul).
    ordered_rows = sorted(
        sensitivity_rows, key=lambda r: _sort_key_for_metric(r, ranking_metric), reverse=True
    )
    for row in ordered_rows:
        if len(groups) >= max_groups:
            break
        node_name = row.get("quant_producer_node") or row.get("producer_node")
        if not node_name or node_name not in node_by_name or node_name in base_set:
            continue
        node = node_by_name[node_name]
        members = [node_name]
        if node.op_type == "Mul" and len(node.input) >= 2:
            for inp in node.input:
                pred = producer_by_tensor.get(inp)
                if pred is not None and pred.op_type == "Sigmoid" and pred.name:
                    members.append(pred.name)
                    if pred.input:
                        conv_p = producer_by_tensor.get(pred.input[0])
                        if conv_p is not None and conv_p.op_type == "Conv" and conv_p.name:
                            members.append(conv_p.name)
        elif node.op_type == "Sigmoid" and node.input:
            conv_p = producer_by_tensor.get(node.input[0])
            if conv_p is not None and conv_p.op_type == "Conv" and conv_p.name:
                members.append(conv_p.name)
        if len(members) > 1:
            _add_group(f"silu:{node_name}", members, "silu_triplet")
        else:
            _add_group(f"node:{node_name}", members, "sensitivity_row")

    return groups[:max_groups]


def save_policy(policy: dict[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    return path

