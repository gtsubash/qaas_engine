#!/usr/bin/env python3
"""Deterministic diversified calibration sampler for QDQ workflows."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def dhash64(path: Path) -> int:
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    diff = gray[:, 1:] > gray[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def brightness_bucket(path: Path) -> str:
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32)
    mean_luma = float(gray.mean())
    if mean_luma < 85.0:
        return "dark"
    if mean_luma < 165.0:
        return "mid"
    return "bright"


def density_bucket(n_objs: int) -> str:
    if n_objs <= 2:
        return "sparse"
    if n_objs <= 7:
        return "medium"
    return "crowded"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_coco_index(ann_path: Path):
    data = json.loads(ann_path.read_text())
    images = {im["id"]: im for im in data["images"]}
    cats_by_img = defaultdict(set)
    count_by_img = defaultdict(int)
    for ann in data["annotations"]:
        img_id = ann["image_id"]
        cats_by_img[img_id].add(ann["category_id"])
        count_by_img[img_id] += 1
    return images, cats_by_img, count_by_img


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample diversified QDQ calibration images.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Source image directory")
    parser.add_argument("--annotations", type=Path, default=None, help="Optional COCO instances JSON")
    parser.add_argument("--out-dir", type=Path, default=Path("calib_imgs"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("runs/calib"))
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-hamming", type=int, default=8, help="dHash dedup threshold")
    parser.add_argument("--clean", action="store_true", help="Remove existing files in --out-dir")
    args = parser.parse_args()

    if args.count < 1:
        raise ValueError(f"--count must be >= 1, got {args.count}")
    if args.count < 32 or args.count > 128:
        print(f"WARNING: --count={args.count} is outside the recommended 32..128 range.")

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    if args.clean:
        for existing in args.out_dir.iterdir():
            if existing.is_file():
                existing.unlink()

    candidates = []
    if args.annotations and args.annotations.exists():
        images, cats_by_img, count_by_img = load_coco_index(args.annotations)
        for img_id, info in images.items():
            p = args.images_dir / info["file_name"]
            if p.is_file():
                candidates.append((img_id, p, set(cats_by_img[img_id]), int(count_by_img[img_id])))
    else:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        files = sorted(p for p in args.images_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
        for idx, p in enumerate(files):
            candidates.append((idx, p, set(), 0))

    rng.shuffle(candidates)

    selected = []
    seen_hashes: list[int] = []
    covered_cats: set[int] = set()
    bucket_counts = defaultdict(int)
    max_per_bucket = max(2, (args.count // 9) + 2)

    def try_add(item, enforce_buckets: bool, require_new_cat: bool) -> bool:
        img_id, p, cats, n_objs = item
        try:
            with Image.open(p) as im:
                im.verify()
            h = dhash64(p)
        except Exception:
            return False

        if any(hamming(h, prev) < args.min_hamming for prev in seen_hashes):
            return False

        b_key = (brightness_bucket(p), density_bucket(n_objs))
        if enforce_buckets and bucket_counts[b_key] >= max_per_bucket:
            return False
        if require_new_cat and cats and len(covered_cats) < 70 and not (cats - covered_cats):
            return False

        selected.append((img_id, p, b_key, cats, n_objs, h))
        seen_hashes.append(h)
        covered_cats.update(cats)
        bucket_counts[b_key] += 1
        return True

    for item in candidates:
        if len(selected) >= args.count:
            break
        try_add(item, enforce_buckets=True, require_new_cat=True)

    for item in candidates:
        if len(selected) >= args.count:
            break
        if any(s[0] == item[0] for s in selected):
            continue
        try_add(item, enforce_buckets=False, require_new_cat=False)

    manifest = []
    sha_lines = []
    used_names: set[str] = set()
    for img_id, p, b_key, cats, n_objs, h in selected:
        out_name = p.name if p.name not in used_names else f"{img_id}_{p.name}"
        dst = args.out_dir / out_name
        shutil.copy2(p, dst)
        try:
            with Image.open(dst) as copied:
                copied.verify()
        except Exception as exc:
            dst.unlink(missing_ok=True)
            print(f"WARNING: skipping corrupted copied image {dst}: {exc}")
            continue
        used_names.add(out_name)
        digest = sha256_file(dst)
        sha_lines.append(f"{digest}  {dst.name}")
        manifest.append({
            "file": dst.name,
            "image_id": img_id,
            "brightness": b_key[0],
            "density": b_key[1],
            "num_categories": len(cats),
            "num_objects": n_objs,
            "dhash64": f"{h:016x}",
            "sha256": digest,
        })

    (args.manifest_dir / "calib_manifest.json").write_text(json.dumps(manifest, indent=2))
    (args.manifest_dir / "calib_sha256.txt").write_text("\n".join(sha_lines) + ("\n" if sha_lines else ""))

    print(
        f"Selected {len(manifest)}/{args.count} images | "
        f"unique_categories={len(covered_cats)} | buckets={dict(sorted(bucket_counts.items()))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

