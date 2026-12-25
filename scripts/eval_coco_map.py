#!/usr/bin/env python3
"""Pure-NumPy COCO val2017 mAP50 / mAP50-95 evaluator for YOLO ONNX models.

Strictly excludes calibration images listed in `--exclude-manifest` (e.g., runs/calib/calib_manifest.json)
so quantization accuracy metrics never leak calibration samples into evaluation.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from qaas.quant.calib import letterbox_rgb


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes, dtype=np.float32)
    half_w = boxes[:, 2] * 0.5
    half_h = boxes[:, 3] * 0.5
    out[:, 0] = boxes[:, 0] - half_w
    out[:, 1] = boxes[:, 1] - half_h
    out[:, 2] = boxes[:, 0] + half_w
    out[:, 3] = boxes[:, 1] + half_h
    return out


def _box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Computes IoU matrix (len(a), len(b)) for xyxy float32 arrays."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def nms_class_aware(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_thresh: float = 0.65,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Class-aware greedy NMS using coordinate offset trick for speed."""
    if len(boxes_xyxy) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    max_coord = float(np.max(boxes_xyxy)) + 4096.0
    offsets = class_ids.astype(np.float32)[:, None] * max_coord
    shifted = boxes_xyxy + offsets

    order = np.argsort(-scores)
    keep: list[int] = []
    areas = np.maximum(0.0, shifted[:, 2] - shifted[:, 0]) * np.maximum(
        0.0, shifted[:, 3] - shifted[:, 1]
    )
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(shifted[i, 0], shifted[rest, 0])
        yy1 = np.maximum(shifted[i, 1], shifted[rest, 1])
        xx2 = np.minimum(shifted[i, 2], shifted[rest, 2])
        yy2 = np.minimum(shifted[i, 3], shifted[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_thresh]

    idx = np.asarray(keep, dtype=np.int64)
    return boxes_xyxy[idx], scores[idx], class_ids[idx]


def decode_yolo_output(
    raw: np.ndarray,
    *,
    scale: float,
    pad: tuple[float, float],
    orig_wh: tuple[int, int],
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.65,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decodes raw YOLO output `(1, 84, N)` or `(1, N, 84)` into original-image xyxy boxes."""
    arr = np.squeeze(raw, axis=0)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D squeezed YOLO output, got shape {arr.shape}")
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T  # (N, 4 + num_classes)
    if arr.shape[1] <= 4:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    xywh = arr[:, :4]
    cls_scores = arr[:, 4:]
    class_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(cls_scores)), class_ids]

    mask = scores >= conf_thresh
    if not np.any(mask):
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    xyxy = _xywh_to_xyxy(xywh[mask])
    scores = scores[mask].astype(np.float32)
    class_ids = class_ids[mask].astype(np.int64)

    # Pre-cap before NMS for speed on dense low-conf thresholds.
    if len(scores) > 3000:
        top = np.argpartition(-scores, 3000)[:3000]
        xyxy, scores, class_ids = xyxy[top], scores[top], class_ids[top]

    boxes, scores, class_ids = nms_class_aware(
        xyxy, scores, class_ids, iou_thresh=iou_thresh, max_det=max_det
    )
    pad_x, pad_y = pad
    orig_w, orig_h = orig_wh
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / scale, 0.0, float(orig_w))
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / scale, 0.0, float(orig_h))
    return boxes, scores, class_ids


def compute_coco_map(
    preds_by_cat: dict[int, list[tuple[int, float, np.ndarray]]],
    gts_by_cat_img: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]],
    iou_thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Computes COCO 101-point interpolated AP50 and AP50:95 across categories with GT."""
    if iou_thresholds is None:
        iou_thresholds = np.linspace(0.50, 0.95, 10, dtype=np.float64)
    recall_points = np.linspace(0.0, 1.0, 101, dtype=np.float64)

    cat_aps = np.full((len(gts_by_cat_img), len(iou_thresholds)), np.nan, dtype=np.float64)
    for c_idx, (cat_id, img_map) in enumerate(sorted(gts_by_cat_img.items())):
        total_gt = sum(int(np.sum(~crowd)) for _, crowd in img_map.values())
        if total_gt == 0:
            continue
        preds = sorted(preds_by_cat.get(cat_id, []), key=lambda x: -x[1])
        if not preds:
            cat_aps[c_idx, :] = 0.0
            continue

        num_p = len(preds)
        matched_map: dict[tuple[int, int], np.ndarray] = {}
        tp = np.zeros((num_p, len(iou_thresholds)), dtype=np.float64)
        fp = np.zeros((num_p, len(iou_thresholds)), dtype=np.float64)

        for p_idx, (img_id, _score, box) in enumerate(preds):
            gt_entry = img_map.get(img_id)
            if gt_entry is None:
                fp[p_idx, :] = 1.0
                continue
            gt_boxes, is_crowd = gt_entry
            ious = _box_iou_matrix(box[None, :], gt_boxes)[0]
            for t_idx, thr in enumerate(iou_thresholds):
                key = (img_id, t_idx)
                matched = matched_map.get(key)
                if matched is None:
                    matched = np.zeros(len(gt_boxes), dtype=bool)
                    matched_map[key] = matched
                best_iou = float(thr) - 1e-9
                best_gt = -1
                for g_idx in range(len(gt_boxes)):
                    if matched[g_idx] and not is_crowd[g_idx]:
                        continue
                    if ious[g_idx] > best_iou:
                        best_iou = float(ious[g_idx])
                        best_gt = g_idx
                if best_gt >= 0:
                    if not is_crowd[best_gt]:
                        matched[best_gt] = True
                        tp[p_idx, t_idx] = 1.0
                else:
                    fp[p_idx, t_idx] = 1.0

        for t_idx in range(len(iou_thresholds)):
            tp_cum = np.cumsum(tp[:, t_idx])
            fp_cum = np.cumsum(fp[:, t_idx])
            rec = tp_cum / float(total_gt)
            prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            # Precision envelope (monotonically decreasing from right to left).
            prec_env = np.maximum.accumulate(prec[::-1])[::-1]
            ap_vals = np.interp(recall_points, rec, prec_env, left=prec_env[0], right=0.0)
            # Strict COCO step interpolation: prec at first recall >= r.
            inds = np.searchsorted(rec, recall_points, side="left")
            step_ap = np.zeros_like(recall_points)
            valid = inds < len(prec_env)
            step_ap[valid] = prec_env[inds[valid]]
            cat_aps[c_idx, t_idx] = float(np.mean(step_ap))

    ap50 = float(np.nanmean(cat_aps[:, 0])) if np.any(np.isfinite(cat_aps[:, 0])) else 0.0
    ap50_95 = float(np.nanmean(cat_aps)) if np.any(np.isfinite(cat_aps)) else 0.0
    return {
        "mAP50": round(ap50, 5),
        "mAP50_95": round(ap50_95, 5),
        "num_eval_categories": int(np.sum(np.isfinite(cat_aps[:, 0]))),
    }


def _evaluate_model(
    model_path: Path,
    eval_items: list[tuple[int, Path, tuple[int, int]]],
    coco_cat_ids: list[int],
    gts_by_cat_img: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]],
    *,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    threads: int,
) -> dict[str, Any]:
    sess_opts = ort.SessionOptions()
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if threads > 0:
        sess_opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    preds_by_cat: dict[int, list[tuple[int, float, np.ndarray]]] = defaultdict(list)
    t0 = time.perf_counter()
    for img_id, img_path, orig_wh in eval_items:
        with Image.open(img_path) as img:
            arr, scale, pad = letterbox_rgb(img, imgsz, imgsz)
        chw = np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...], dtype=np.float32)
        raw = sess.run([out_name], {in_name: chw})[0]
        boxes, scores, class_ids = decode_yolo_output(
            raw,
            scale=scale,
            pad=pad,
            orig_wh=orig_wh,
            conf_thresh=conf,
            iou_thresh=iou,
            max_det=max_det,
        )
        for box, score, cls_i in zip(boxes, scores, class_ids):
            if 0 <= int(cls_i) < len(coco_cat_ids):
                preds_by_cat[coco_cat_ids[int(cls_i)]].append((img_id, float(score), box))
    elapsed_s = round(time.perf_counter() - t0, 2)

    metrics = compute_coco_map(preds_by_cat, gts_by_cat_img)
    metrics["model"] = str(model_path)
    metrics["size_mb"] = round(model_path.stat().st_size / (1024 * 1024), 3)
    metrics["elapsed_s"] = elapsed_s
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO ONNX models on held-out COCO val2017.")
    parser.add_argument("--models", nargs="+", type=Path, required=True, help="ONNX paths (first = FP32 ref)")
    parser.add_argument("--images-dir", type=Path, default=Path.home() / "datasets/coco2017/val2017")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path.home() / "datasets/coco2017/annotations/instances_val2017.json",
    )
    parser.add_argument("--exclude-manifest", type=Path, default=Path("runs/calib/calib_manifest.json"))
    parser.add_argument("--max-images", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.65)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    excluded_ids: set[int] = set()
    if args.exclude_manifest and args.exclude_manifest.exists():
        manifest = json.loads(args.exclude_manifest.read_text(encoding="utf-8"))
        excluded_ids = {int(entry["image_id"]) for entry in manifest if "image_id" in entry}

    ann = json.loads(args.annotations.read_text(encoding="utf-8"))
    coco_cat_ids = sorted(int(c["id"]) for c in ann["categories"])

    pool = []
    for img in ann["images"]:
        img_id = int(img["id"])
        if img_id in excluded_ids:
            continue
        p = args.images_dir / img["file_name"]
        if p.is_file():
            pool.append((img_id, p, (int(img["width"]), int(img["height"]))))
    pool.sort(key=lambda x: x[0])
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    eval_items = pool[: args.max_images]
    eval_ids = {item[0] for item in eval_items}

    gt_boxes_tmp: dict[tuple[int, int], list[list[float]]] = defaultdict(list)
    gt_crowd_tmp: dict[tuple[int, int], list[bool]] = defaultdict(list)
    for a in ann["annotations"]:
        img_id = int(a["image_id"])
        if img_id not in eval_ids:
            continue
        x, y, w, h = a["bbox"]
        cat_id = int(a["category_id"])
        gt_boxes_tmp[(cat_id, img_id)].append([x, y, x + w, y + h])
        gt_crowd_tmp[(cat_id, img_id)].append(bool(a.get("iscrowd", 0)))

    gts_by_cat_img: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)
    for (cat_id, img_id), boxes in gt_boxes_tmp.items():
        gts_by_cat_img[cat_id][img_id] = (
            np.asarray(boxes, dtype=np.float32),
            np.asarray(gt_crowd_tmp[(cat_id, img_id)], dtype=bool),
        )

    results = []
    ref_m50 = ref_m50_95 = None
    for m_path in args.models:
        res = _evaluate_model(
            m_path,
            eval_items,
            coco_cat_ids,
            gts_by_cat_img,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            threads=args.threads,
        )
        if ref_m50 is None:
            ref_m50 = res["mAP50"]
            ref_m50_95 = res["mAP50_95"]
        res["delta_mAP50"] = round(res["mAP50"] - ref_m50, 5)
        res["delta_mAP50_95"] = round(res["mAP50_95"] - ref_m50_95, 5)
        results.append(res)
        print(
            f"{m_path}: mAP50={res['mAP50']:.5f} (d={res['delta_mAP50']:+.5f}) | "
            f"mAP50-95={res['mAP50_95']:.5f} (d={res['delta_mAP50_95']:+.5f}) | "
            f"size={res['size_mb']} MB | time={res['elapsed_s']}s"
        )

    payload = {
        "num_eval_images": len(eval_items),
        "excluded_calib_ids": len(excluded_ids),
        "seed": args.seed,
        "conf": args.conf,
        "iou": args.iou,
        "results": results,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
