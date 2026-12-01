#!/usr/bin/env python3
"""
build_augmentation_baseline.py -- standard image-augmentation control
(rebuttal Experiment 9, ARR review 36pC's ask for "standard image
augmentations" as a missing baseline/comparison).

Directly tests the paper's central premise: that EXACT semantics-preserving
re-rendering (RENDEQ's K=8 style-varied but data-identical images) is what
REA needs, as opposed to any generic perturbation. Applies ordinary,
non-semantics-guaranteed pixel-level augmentations to a SINGLE fixed base
image (rendering 0 of each v4 instance) K=8 times, runs inference on each
augmented copy, and computes the same REA/RM signals RENDEQ's re-renderings
use -- an apples-to-apples comparison at matched K.

Augmentation set (8 distinct, individually mild transforms, chosen to be
representative "standard" augmentations, not adversarial or degenerate):
  1. identity (a true rendering-0 pass, the K=1 anchor)
  2. slight rotation (+/- 3 degrees)
  3. slight crop + resize back (5% border crop)
  4. brightness jitter (+/-15%)
  5. contrast jitter (+/-15%)
  6. Gaussian blur (radius 1.0)
  7. JPEG re-compression (quality 40)
  8. slight translation (shift a few pixels, fill with white)

None of these touch the underlying data -- unlike RENDEQ's re-renderings,
which change palette/theme/library/etc. while keeping every plotted number
identical, these perturb the SAME rendered pixels, so any answer instability
here reflects generic vision-model brittleness to pixel noise, not
disagreement traceable to a controlled style factor.

Usage:
    python3 build_augmentation_baseline.py --manifest data/rendeq_v4/manifest.jsonl \\
        --img-dir data/rendeq_v4/images --out data/rendeq_v4_augcontrol
"""
import argparse
import io
import json
import os

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance


def augment(img: Image.Image, idx: int, rng: np.random.Generator) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size

    if idx == 0:
        return img  # identity / K=1 anchor

    if idx == 1:
        angle = float(rng.uniform(-3, 3))
        return img.rotate(angle, resample=Image.BICUBIC, fillcolor=(255, 255, 255))

    if idx == 2:
        crop_frac = 0.05
        left, top = int(w * crop_frac), int(h * crop_frac)
        right, bottom = w - left, h - top
        return img.crop((left, top, right, bottom)).resize((w, h), Image.BICUBIC)

    if idx == 3:
        factor = float(rng.uniform(0.85, 1.15))
        return ImageEnhance.Brightness(img).enhance(factor)

    if idx == 4:
        factor = float(rng.uniform(0.85, 1.15))
        return ImageEnhance.Contrast(img).enhance(factor)

    if idx == 5:
        return img.filter(ImageFilter.GaussianBlur(radius=1.0))

    if idx == 6:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=40)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    if idx == 7:
        dx, dy = int(rng.integers(-8, 9)), int(rng.integers(-8, 9))
        canvas = Image.new("RGB", (w, h), (255, 255, 255))
        canvas.paste(img, (dx, dy))
        return canvas

    raise ValueError(f"no augmentation defined for idx={idx}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=200)
    args = ap.parse_args()

    manifest_recs = [json.loads(l) for l in open(args.manifest, encoding="utf-8")]
    out_img_dir = os.path.join(args.out, "images")
    os.makedirs(out_img_dir, exist_ok=True)
    out_manifest_path = os.path.join(args.out, "manifest.jsonl")

    rng = np.random.default_rng(args.seed)
    n_written = 0
    with open(out_manifest_path, "w", encoding="utf-8") as fh:
        for rec in manifest_recs:
            rend0 = rec["renderings"][0]
            img0_path = os.path.join(args.img_dir, rend0["image"])
            if not os.path.exists(img0_path):
                continue
            base_img = Image.open(img0_path)

            new_renderings = []
            for k in range(8):
                aug_img = augment(base_img, k, rng)
                out_name = f"{rec['instance_id']}__aug{k}.png"
                aug_img.save(os.path.join(out_img_dir, out_name))
                new_renderings.append({
                    "index": k,
                    "style": {"augmentation": ["identity", "rotate", "crop", "brightness",
                                               "contrast", "blur", "jpeg", "translate"][k]},
                    "image": out_name,
                })

            out_rec = dict(rec)
            out_rec["renderings"] = new_renderings
            out_rec["split"] = "augmentation_control"
            fh.write(json.dumps(out_rec, default=str) + "\n")
            n_written += 1

    meta = {"split": "augmentation_control", "source_manifest": args.manifest,
            "n_written": n_written, "K": 8, "seed": args.seed,
            "augmentations": ["identity", "rotate(+/-3deg)", "crop(5%)+resize",
                              "brightness(+/-15%)", "contrast(+/-15%)",
                              "gaussian_blur(r=1.0)", "jpeg_recompress(q=40)",
                              "translate(+/-8px)"]}
    with open(os.path.join(args.out, "build_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(f"[aug-control] wrote {n_written} instances -> {out_manifest_path}")


if __name__ == "__main__":
    main()
