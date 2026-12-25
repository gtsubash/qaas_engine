---
name: calib-sampler
description: Builds a diversified, deterministic 32-64 image QDQ calibration set in calib_imgs/ from COCO val2017 (or a local image pool) using category coverage, brightness/density bucketing, perceptual deduplication, and SHA-256 manifest output.
---

# Calibration Sampler

## Scope
- **Script:** `scripts/sample_calib.py`
- **Outputs:** `calib_imgs/` (gitignored), `runs/calib/calib_manifest.json`, `runs/calib/calib_sha256.txt`
- **Contract boundary:** Never mix calibration images into accuracy/mAP test splits; keep preprocessing/export contracts out of `qaas/quant/sensitivity.py`.

## Sampling Rules
1. **Deterministic seed:** Always accept `--seed` (default `42`) and `--count` (default `64`, clamp/warn outside `32..128`).
2. **Stratify before top-up:** Balance `(brightness, density)` buckets (`dark`/`mid`/`bright` × `sparse`/`medium`/`crowded`), maximize unique COCO category coverage first, then fill remaining slots.
3. **Deduplicate:** Drop near-identical thumbnails using average/difference hash (dHash) Hamming distance before copying.
4. **Verify integrity:** Validate every copied image with `PIL.Image.verify()` and record `sha256` hashes.

## Verification
```bash
cd ~/qaas_engine
.venv/bin/python -m py_compile scripts/sample_calib.py
.venv/bin/python scripts/sample_calib.py --help

