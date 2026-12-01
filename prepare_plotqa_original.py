#!/usr/bin/env python3
"""Adversarial audit A5 (2026-11-29): PlotQA's own image for each real-anchor (v3) instance.

An instance qualifies when PlotQA's chart shows exactly the data RENDEQ re-rendered: every bar instance
(single series, all categories kept) and every line instance whose original chart has at most 3 series
(the adapter keeps the first 3). The same question and answer key apply to the original image.
Images are read from data/plotqa_val_download/png.tar.gz (validation split, 'png/<image_index>.png'),
only the needed members, each name checked, written to a path built here, RGBA flattened onto white.

Writes data/rendeq_real_original/{manifest.jsonl, images/, build_meta.json}, one rendering per instance.
Run from the repository root with an env that has PIL:
    ~/miniconda3/envs/rendequiv/bin/python prepare_plotqa_original.py
"""
import io, json, os, re, tarfile
from PIL import Image

SRC = "data/rendeq_real_anchor_v3/manifest.jsonl"
TAR = "data/plotqa_val_download/png.tar.gz"
OUT = "data/rendeq_real_original"


def main():
    rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    keep = [r for r in rows if r["family"] == "bar" or (r["family"] == "line" and (r.get("n_series_original") or 99) <= 3)]
    want = {int(r["plotqa_image_index"]): r for r in keep}
    os.makedirs(f"{OUT}/images", exist_ok=True)
    got = {}
    pat = re.compile(r"^(?:\./)?png/(\d+)\.png$")
    with tarfile.open(TAR, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            g = pat.match(m.name)
            if not g or int(g.group(1)) not in want:
                continue
            idx = int(g.group(1))
            img = Image.open(io.BytesIO(tf.extractfile(m).read()))
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGBA"); bg = Image.new("RGB", img.size, (255, 255, 255)); bg.paste(img, mask=img.split()[-1]); img = bg
            else:
                img = img.convert("RGB")
            name = f"{want[idx]['instance_id']}__orig.png"
            img.save(f"{OUT}/images/{name}"); got[idx] = name
            if len(got) == len(want):
                break
    n = 0
    with open(f"{OUT}/manifest.jsonl", "w", encoding="utf-8") as fh:
        for r in keep:
            idx = int(r["plotqa_image_index"])
            if idx not in got:
                continue
            rec = dict(r); rec["renderings"] = [{"index": 0, "style": {"source": "plotqa_original", "plotqa_image_index": idx}, "image": got[idx]}]
            rec["split"] = "plotqa_original"
            fh.write(json.dumps(rec, default=str) + "\n"); n += 1
    json.dump({"split": "plotqa_original", "source_manifest": SRC, "n_eligible": len(keep), "n_written": n,
               "rule": "bar: all; line: original chart has <= 3 series"}, open(f"{OUT}/build_meta.json", "w"), indent=1)
    print(f"[plotqa-original] eligible {len(keep)}, written {n} -> {OUT}")


if __name__ == "__main__":
    main()
