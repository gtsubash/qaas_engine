from __future__ import annotations

import gc
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, shape_inference

_FLOAT_TYPES = frozenset({TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE})


def _collect_float_tensors(model: onnx.ModelProto) -> list[str]:
    """Returns unique float activation & input tensor names (excluding initializers and Constants)."""
    inferred = onnx.ModelProto()
    inferred.CopyFrom(model)
    try:
        inferred = shape_inference.infer_shapes(inferred)
    except Exception:
        pass

    initializers = {i.name for i in inferred.graph.initializer if i.name}
    known: dict[str, int] = {}
    for container in (inferred.graph.input, inferred.graph.value_info, inferred.graph.output):
        for vi in container:
            elem_type = vi.type.tensor_type.elem_type
            if vi.name and elem_type:
                known[vi.name] = elem_type

    targets: list[str] = []
    seen: set[str] = set()
    for inp in inferred.graph.input:
        if inp.name and inp.name not in initializers and known.get(inp.name) in _FLOAT_TYPES:
            targets.append(inp.name)
            seen.add(inp.name)
    for node in inferred.graph.node:
        if node.op_type == "Constant":
            continue
        for out_name in node.output:
            if out_name and out_name not in seen and out_name not in initializers:
                if known.get(out_name) in _FLOAT_TYPES:
                    targets.append(out_name)
                    seen.add(out_name)
    return targets


def _save_ort_calib_cache(ranges: dict[str, tuple[float, float]], cache_path: Path) -> Path:
    """Writes an ORT-compatible `TensorsData` JSON calibration cache file."""
    data: dict[str, Any] = {}
    for name, (lo, hi) in ranges.items():
        lo_f = float(lo)
        hi_f = float(hi)
        if not np.isfinite(lo_f):
            lo_f = 0.0
        if not np.isfinite(hi_f) or hi_f < lo_f:
            hi_f = lo_f + 1e-6
        data[name] = {
            "lowest": {"data": [lo_f], "dtype": "float32", "CLS": "numpy.array"},
            "highest": {"data": [hi_f], "dtype": "float32", "CLS": "numpy.array"},
            "CLS": "TensorData",
        }
    payload = {
        "CLS": "TensorsData",
        "data": data,
        "calibration_method": {"CLS": "CalibrationMethod", "value": "CalibrationMethod.MinMax"},
        "smooth_quant": False,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return cache_path


def _percentile_from_hist(
    counts: np.ndarray,
    lo: float,
    hi: float,
    percentile: float,
    *,
    ensure_zero: bool = True,
) -> tuple[float, float]:
    """Computes symmetric-tail (100-p, p) percentile range from a fixed-bin histogram."""
    total = float(counts.sum())
    if total <= 0.0 or hi <= lo:
        return (min(lo, 0.0), max(hi, 0.0)) if ensure_zero else (lo, hi)

    tail = max(0.0, (100.0 - percentile) * 0.5) / 100.0
    cdf = np.cumsum(counts, dtype=np.float64) / total
    edges = np.linspace(lo, hi, len(counts) + 1, dtype=np.float64)

    lo_idx = int(np.searchsorted(cdf, tail, side="left"))
    hi_idx = int(np.searchsorted(cdf, 1.0 - tail, side="left"))
    lo_idx = min(max(lo_idx, 0), len(counts) - 1)
    hi_idx = min(max(hi_idx, 0), len(counts) - 1)

    p_lo = float(edges[lo_idx])
    p_hi = float(edges[hi_idx + 1])
    if ensure_zero:
        p_lo = min(p_lo, 0.0)
        p_hi = max(p_hi, 0.0)
    if p_hi <= p_lo:
        p_hi = p_lo + 1e-6
    return p_lo, p_hi


def compute_streaming_percentile_cache(
    fp32_model_path: str | Path,
    batches: list[dict[str, np.ndarray]],
    cache_out_path: str | Path,
    *,
    percentile: float = 99.9,
    num_bins: int = 2048,
    max_calib_batches: int | None = None,
    unclipped_substrings: tuple[str, ...] | list[str] | None = None,
    fp32_model: onnx.ModelProto | None = None,
    work_dir: str | Path | None = None,
) -> Path:
    """Computes constant-memory two-pass streaming percentile activation ranges into an ORT cache.

    Avoids ORT Entropy calibrator OOM on low-RAM WSL2 VMs by storing only fixed-size
    `num_bins` histograms per tensor rather than buffering full activations across batches.
    """
    if not (0.0 < percentile <= 100.0):
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    if num_bins < 16:
        raise ValueError(f"num_bins must be >= 16, got {num_bins}")
    if not batches:
        raise ValueError("batches must be non-empty for streaming calibration")

    model = onnx.ModelProto()
    if fp32_model is not None:
        model.CopyFrom(fp32_model)
    else:
        model.CopyFrom(onnx.load(str(fp32_model_path)))

    targets = _collect_float_tensors(model)
    graph_inputs = {i.name for i in model.graph.input if i.name}
    inits = {i.name for i in model.graph.initializer if i.name}
    input_targets = [t for t in targets if t in graph_inputs and t not in inits]
    node_targets = [t for t in targets if t not in graph_inputs]

    existing_outs = {o.name for o in model.graph.output if o.name}
    for name in node_targets:
        if name not in existing_outs:
            model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
            existing_outs.add(name)

    parent = Path(work_dir) if work_dir is not None else Path(cache_out_path).parent
    tmp_dir = parent / f"_stream_calib_{uuid.uuid4().hex}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    aug_path = tmp_dir / "calib_aug.onnx"

    try:
        onnx.save(model, str(aug_path))
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(
            str(aug_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        sess_inputs = {i.name for i in sess.get_inputs()}
        sess_outs = [o.name for o in sess.get_outputs() if o.name in set(node_targets)]
        sample_batches = batches[:max_calib_batches] if max_calib_batches else batches

        mins: dict[str, float] = {}
        maxs: dict[str, float] = {}

        # Pass 1: global online min/max per tensor (O(num_tensors) memory).
        for feed in sample_batches:
            f = {k: v for k, v in feed.items() if k in sess_inputs}
            for name in input_targets:
                if name in f:
                    arr = f[name]
                    lo = float(np.min(arr))
                    hi = float(np.max(arr))
                    if np.isfinite(lo) and np.isfinite(hi):
                        mins[name] = min(mins.get(name, lo), lo)
                        maxs[name] = max(maxs.get(name, hi), hi)
            if sess_outs:
                vals = sess.run(sess_outs, f)
                for name, arr in zip(sess_outs, vals):
                    if arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
                        continue
                    lo = float(np.min(arr))
                    hi = float(np.max(arr))
                    if np.isfinite(lo) and np.isfinite(hi):
                        mins[name] = min(mins.get(name, lo), lo)
                        maxs[name] = max(maxs.get(name, hi), hi)
                del vals

        # Pass 2: fixed-bin histograms using pass-1 bounds (constant RAM).
        # Tensors matching `unclipped_substrings` (e.g., sparse YOLO `cv3` logits or `Softmax`)
        # skip histogram clipping and retain exact Pass-1 MinMax bounds.
        unclip_pats = tuple(s for s in (unclipped_substrings or ()) if s)
        hists: dict[str, np.ndarray] = {
            name: np.zeros(num_bins, dtype=np.int64)
            for name in mins
            if maxs[name] > mins[name] and not any(pat in name for pat in unclip_pats)
        }
        for feed in sample_batches:
            f = {k: v for k, v in feed.items() if k in sess_inputs}
            for name in input_targets:
                if name in f and name in hists:
                    h, _ = np.histogram(f[name], bins=num_bins, range=(mins[name], maxs[name]))
                    hists[name] += h
            if sess_outs:
                vals = sess.run(sess_outs, f)
                for name, arr in zip(sess_outs, vals):
                    if name not in hists or arr.size == 0:
                        continue
                    h, _ = np.histogram(arr, bins=num_bins, range=(mins[name], maxs[name]))
                    hists[name] += h
                del vals

        ranges: dict[str, tuple[float, float]] = {}
        for name, lo in mins.items():
            hi = maxs[name]
            if name in hists:
                ranges[name] = _percentile_from_hist(hists[name], lo, hi, percentile)
            else:
                ranges[name] = (min(lo, 0.0), max(hi, 0.0) if hi > lo else max(hi, 0.0) + 1e-6)

        del sess, hists
        gc.collect()
        return _save_ort_calib_cache(ranges, Path(cache_out_path))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
