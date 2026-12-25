from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import onnx
from onnx import numpy_helper, shape_inference

RISKY_OPS = {
    "Einsum",
    "GridSample",
    "NonMaxSuppression",
    "Loop",
    "If",
    "ScatterND",
    "Resize",
}


def analyze_onnx(
    model_path: str | Path,
    *,
    model: onnx.ModelProto | None = None,
) -> dict[str, Any]:
    path = Path(model_path)
    if model is None:
        model = onnx.load(str(path))
    onnx.checker.check_model(model)

    try:
        inferred = shape_inference.infer_shapes(model)
    except Exception:
        inferred = model

    graph = inferred.graph
    initializers = {
        init.name: numpy_helper.to_array(init) for init in graph.initializer
    }
    weight_bytes = sum(arr.nbytes for arr in initializers.values())

    op_counts = Counter(node.op_type for node in graph.node)
    inputs: list[dict[str, Any]] = []
    for inp in graph.input:
        tensor_type = inp.type.tensor_type
        dims: list[str] = []
        is_dynamic = False
        if tensor_type.HasField("shape"):
            for dim in tensor_type.shape.dim:
                if dim.dim_param:
                    dims.append(dim.dim_param)
                    is_dynamic = True
                elif dim.dim_value > 0:
                    dims.append(str(dim.dim_value))
                else:
                    dims.append("0")
                    is_dynamic = True
        inputs.append(
            {
                "name": inp.name,
                "elem_type": tensor_type.elem_type,
                "shape": dims,
                "dynamic": is_dynamic,
            }
        )

    risky_ops = sorted({n.op_type for n in graph.node if n.op_type in RISKY_OPS})
    qdq_nodes = sum(
        1 for n in graph.node if n.op_type in {"QuantizeLinear", "DequantizeLinear"}
    )

    return {
        "model_path": str(path.resolve()),
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 3),
        "ir_version": model.ir_version,
        "opsets": {imp.domain or "ai.onnx": imp.version for imp in model.opset_import},
        "num_nodes": len(graph.node),
        "num_initializers": len(initializers),
        "weight_mb": round(weight_bytes / (1024 * 1024), 3),
        "qdq_nodes": qdq_nodes,
        "inputs": inputs,
        "top_ops": op_counts.most_common(12),
        "risky_ops": risky_ops,
    }

