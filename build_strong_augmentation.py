#!/usr/bin/env python3
"""Adversarial audit A4 (2026-11-29): a STRONG pixel-augmentation arm.

The standard pixel arm (build_augmentation_baseline.py) uses mild edits, so "re-rendering beats pixel
augmentation" could reflect perturbation strength rather than exactness. This arm applies eight strong
edits to the same rendering 0 of every merged instance. Answer preservation is NOT guaranteed (a crop or
heavy blur can remove what the question needs), which is part of what the experiment measures.

  0 identity                    4 colour inversion
  1 rotation 12-18 deg (+/-)    5 JPEG quality 10
  2 15% border crop + resize    6 Gaussian blur radius 2.5
  3 downscale to 40% and back   7 translation by 25-40 px (+/-) on each axis

Writes data/rendeq_{v}_strongaug/{manifest.jsonl, images/} for v in v4 v5 v6, from the merged manifests
(each record's image_dir says where its rendering 0 lives). Run from the repository root with an env
that has PIL:   ~/miniconda3/envs/rendequiv/bin/python build_strong_augmentation.py
"""
import io
import json
import os

import numpy as np
from PIL import Image, ImageFilter, ImageOps

NAMES = ["identity", "rotate_strong", "crop15", "downscale40", "invert", "jpeg10", "blur2.5", "translate_strong"]


def augment(img, idx, rng):
    img = img.convert("RGB"); w, h = img.size
    if idx == 0:
        return img
    if idx == 1:
        ang = float(rng.uniform(12, 18)) * (1 if rng.random() < 0.5 else -1)
        return img.rotate(ang, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    if idx == 2:
        l, t = int(w * 0.15), int(h * 0.15)
        return img.crop((l, t, w - l, h - t)).resize((w, h), Image.BICUBIC)
    if idx == 3:
        return img.resize((max(1, int(w * 0.4)), max(1, int(h * 0.4))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    if idx == 4:
        return ImageOps.invert(img)
    if idx == 5:
        buf = io.BytesIO(); img.save(buf, format="JPEG", quality=10); buf.seek(0)
        return Image.open(buf).convert("RGB")
    if idx == 6:
        return img.filter(ImageFilter.GaussianBlur(radius=2.5))
    if idx == 7:
        dx = int(rng.integers(25, 41)) * (1 if rng.random() < 0.5 else -1)
        dy = int(rng.integers(25, 41)) * (1 if rng.random() < 0.5 else -1)
        canvas = Image.new("RGB", (w, h), (255, 255, 255)); canvas.paste(img, (dx, dy))
        return canvas
    raise ValueError(idx)


def main():
    rng = np.random.default_rng(300)
    for v in ["v4", "v5", "v6"]:
        out = os.environ.get("SAUG_ROOT", "data") + f"/rendeq_{v}_strongaug"; os.makedirs(f"{out}/images", exist_ok=True)
        n = 0
        with open(f"{out}/manifest.jsonl", "w", encoding="utf-8") as fh:
            for line in open(f"data/rendeq_{v}_merged/manifest.jsonl", encoding="utf-8"):
                rec = json.loads(line)
                base = Image.open(os.path.join(rec["image_dir"], rec["renderings"][0]["image"]))
                rends = []
                for k in range(8):
                    name = f"{rec['instance_id']}__saug{k}.png"
                    augment(base, k, rng).save(f"{out}/images/{name}")
                    rends.append({"index": k, "style": {"augmentation": NAMES[k]}, "image": name})
                rec = dict(rec); rec.pop("image_dir", None)
                rec["renderings"] = rends; rec["split"] = "strong_augmentation_control"
                fh.write(json.dumps(rec, default=str) + "\n"); n += 1
        json.dump({"split": "strong_augmentation_control", "source": f"data/rendeq_{v}_merged/manifest.jsonl",
                   "n_written": n, "K": 8, "seed": 300, "augmentations": NAMES},
                  open(f"{out}/build_meta.json", "w"), indent=1)
        print(f"[strong-aug] {v}: wrote {n} instances -> {out}")


if __name__ == "__main__":
    main()
