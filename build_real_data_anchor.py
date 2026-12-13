#!/usr/bin/env python3
"""
build_real_data_anchor.py -- real-data external-validity anchor (rebuttal
Experiment 6, ARR review mTxy: "why were [out-of-style split and real-data
anchor] neither run, and can you provide even a small real chart validation
to show REA and RM behavior transfers beyond the synthetic generator?").

Extracts real (label, value) tables from PlotQA (Methani et al. 2020, already
cited in main.tex's related work; CC-BY-4.0), builds RENDEQ Data objects from
them (real title, real category/series names, real numeric values -- nothing
synthesized except the K=8 style draws), then reuses RENDEQ's own
make_question/render_instance/self_check_instance unchanged, so every
downstream artifact (question programs, exact-answer computation, self-check
invariant, image rendering) is IDENTICAL code to the fully-synthetic splits.
Only the data source changes.

PlotQA annotations file (validation split, ~350K records covering
vbar_categorical/hbar_categorical/line/dot_line) must already be downloaded
from the PlotQA release (we used gdown, because Google Drive blocks plain
curl/wget for large files). Pass its path with --annotations.

Maps PlotQA plot types -> RENDEQ families:
    vbar_categorical, hbar_categorical -> bar
    line, dot_line                     -> line
(RENDEQ's grouped_bar/stacked_bar/scatter/pie/log_axis have no direct PlotQA
analogue and are not attempted here -- this anchor covers 2 of RENDEQ's 7
families, the two PlotQA actually provides.)

Usage:
    python3 build_real_data_anchor.py --out data/rendeq_real_anchor --n-per-family 175 --K 8
    (350 total = 175 bar + 175 line, matching the other splits' total N)
"""
import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

from rendeq_generator import (
    Data, Instance, make_question, render_instance, self_check_instance,
    sample_distinct_styles, _instance_record,
)

PLOTQA_ANNOTATIONS = "/tmp/plotqa_download/annotations_val.json"

BAR_TYPES = {"vbar_categorical", "hbar_categorical"}
LINE_TYPES = {"line", "dot_line"}


def load_plotqa_bar_candidates(annotations: List[dict]) -> List[dict]:
    """Single-series bar records with clean, distinct labels/values -- the
    simplest real-data mapping onto RENDEQ's bar family (Data.labels = 1D
    categories, Data.values = 1D numbers, matching sample_bar's own shape)."""
    out = []
    for d in annotations:
        if d["type"] not in BAR_TYPES or len(d["models"]) != 1:
            continue
        m = d["models"][0]
        # PlotQA stores a vertical bar chart's categories in x and values in y, but a horizontal
        # bar chart's values in x and categories in y. Versions before 2026-11-29 read x as the
        # labels for both, which turned 59 of that version's 175 bar instances into bars whose heights were years.
        if d["type"] == "hbar_categorical":
            labels, values = m.get("y"), m.get("x")
        else:
            labels, values = m.get("x"), m.get("y")
        if not labels or not values or len(labels) != len(values):
            continue
        if len(labels) < 3 or len(labels) > 8:       # keep renderable, comparable to synthetic n_series range
            continue
        if len(set(labels)) != len(labels):           # skip duplicate-category records
            continue
        try:
            values = [float(v) for v in values]
        except (TypeError, ValueError):
            continue
        if any(v != v for v in values):                # NaN check
            continue
        out.append({
            "title": d["general_figure_info"]["title"]["text"],
            "labels": [str(l) for l in labels],
            "values": values,
            "plotqa_image_index": d.get("image_index"),
            "plotqa_type": d["type"],
            "n_series_original": len(d["models"]),
        })
    return out


def load_plotqa_line_candidates(annotations: List[dict]) -> List[dict]:
    """Multi-series line records -- Data.labels = series names, Data.x =
    shared x-coordinates, Data.values = 2D (series x points), matching
    sample_line's own shape. Real x-axis categories (years) come from
    general_figure_info.x_axis.major_labels, which repeats once per series in
    PlotQA's own storage format -- take the first n_points entries only."""
    out = []
    for d in annotations:
        if d["type"] not in LINE_TYPES or len(d["models"]) < 2:
            continue
        n_pts = len(d["models"][0].get("y", []))
        if n_pts < 3 or n_pts > 10:
            continue
        if any(len(m.get("y", [])) != n_pts for m in d["models"][:3]):
            continue  # series length mismatch, skip

        series_names = [str(m["name"]) for m in d["models"][:3]]  # cap at 3 series
        if len(set(series_names)) != len(series_names):
            continue
        try:
            series_values = [[float(v) for v in m["y"][:n_pts]] for m in d["models"][:3]]
        except (TypeError, ValueError):
            continue
        if any(v != v for series in series_values for v in series):
            continue

        x_labels = d["general_figure_info"]["x_axis"].get("major_labels", {}).get("values")
        if x_labels and len(x_labels) >= n_pts:
            x_categories = x_labels[:n_pts]
        else:
            x_categories = None  # fall back to plain integer x below

        out.append({
            "title": d["general_figure_info"]["title"]["text"],
            "labels": series_names,
            "values": series_values,
            "x_categories": x_categories,
            "plotqa_image_index": d.get("image_index"),
            "plotqa_type": d["type"],
            "n_series_original": len(d["models"]),
        })
    return out


def build_bar_data(rec: dict) -> Data:
    return Data(
        family="bar",
        labels=rec["labels"],
        values=np.array(rec["values"], dtype=float),
        meta={"real_source": "PlotQA", "title": rec["title"]},
    )


def build_line_data(rec: dict) -> Data:
    n_pts = len(rec["values"][0])
    x = np.arange(1, n_pts + 1, dtype=float)  # RENDEQ's line renderer plots against numeric x
    return Data(
        family="line",
        labels=rec["labels"],
        values=np.array(rec["values"], dtype=float),
        x=x,
        meta={"real_source": "PlotQA", "title": rec["title"],
              "x_categories": rec.get("x_categories")},  # kept for provenance/question text only
    )


def build_real_instance(rng, data: Data, K: int) -> Optional[Instance]:
    q, a = make_question(data, rng)
    styles = sample_distinct_styles(rng, K)
    inst = Instance(data=data, question=q, answer=a, styles=styles, images=[])
    # instance_id includes a short hash of the title so it's traceable back to
    # its PlotQA source without storing the full title in every filename
    import hashlib
    # Title plus data: two PlotQA charts can share a title (it collided once in v2, 2026-11-28).
    key = data.meta.get("title", "") + "|" + "|".join(map(str, data.labels)) + "|" + np.asarray(data.values).tobytes().hex()
    title_hash = hashlib.sha256(key.encode()).hexdigest()[:10]
    inst.instance_id = f"real-{data.family}-{q.qtype}-{title_hash}"
    return inst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default=PLOTQA_ANNOTATIONS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-family", type=int, default=175,
                    help="instances per family (bar, line); total N = 2x this")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    print(f"[real-anchor] loading PlotQA annotations from {args.annotations} ...")
    with open(args.annotations, encoding="utf-8") as fh:
        annotations = json.load(fh)
    print(f"[real-anchor] {len(annotations)} raw PlotQA records loaded")

    bar_candidates = load_plotqa_bar_candidates(annotations)
    line_candidates = load_plotqa_line_candidates(annotations)
    print(f"[real-anchor] usable candidates: {len(bar_candidates)} bar, {len(line_candidates)} line")

    if len(bar_candidates) < args.n_per_family or len(line_candidates) < args.n_per_family:
        print(f"[real-anchor] WARNING: fewer usable candidates than requested "
              f"n-per-family={args.n_per_family} for at least one family; "
              f"will use all available instead of failing.", file=sys.stderr)

    rng = np.random.default_rng(args.seed)
    rng.shuffle(bar_candidates)
    rng.shuffle(line_candidates)
    bar_candidates = bar_candidates[:args.n_per_family]
    line_candidates = line_candidates[:args.n_per_family]

    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest_path = os.path.join(args.out, "manifest.jsonl")

    n_written, n_skipped = 0, 0
    provenance = []
    with open(manifest_path, "w", encoding="utf-8") as fh:
        for fam_name, candidates, builder in [
            ("bar", bar_candidates, build_bar_data),
            ("line", line_candidates, build_line_data),
        ]:
            for rec in candidates:
                data = builder(rec)
                inst = build_real_instance(rng, data, args.K)
                if inst is None:
                    n_skipped += 1
                    continue
                probs = self_check_instance(inst)
                if probs:
                    n_skipped += 1
                    continue
                render_instance(inst, img_dir, prefix="")
                out_rec = _instance_record(inst)
                out_rec["split"] = "real_data_anchor"
                out_rec["real_source_title"] = data.meta.get("title")
                out_rec["plotqa_image_index"] = rec.get("plotqa_image_index")
                out_rec["plotqa_type"] = rec.get("plotqa_type")
                out_rec["n_series_original"] = rec.get("n_series_original")
                fh.write(json.dumps(out_rec, default=str) + "\n")
                provenance.append({"instance_id": inst.instance_id,
                                   "family": fam_name,
                                   "plotqa_title": data.meta.get("title"),
                                   "plotqa_image_index": rec.get("plotqa_image_index"),
                                   "plotqa_type": rec.get("plotqa_type"),
                                   "n_series_original": rec.get("n_series_original")})
                n_written += 1

    with open(os.path.join(args.out, "provenance.json"), "w", encoding="utf-8") as fh:
        json.dump(provenance, fh, indent=2)

    meta = {"split": "real_data_anchor", "source": "PlotQA (Methani et al. 2020) validation split",
            "n_written": n_written, "n_skipped": n_skipped, "K": args.K, "seed": args.seed,
            "families": ["bar", "line"]}
    with open(os.path.join(args.out, "build_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(f"[real-anchor] wrote {n_written} instances (skipped {n_skipped}) -> {manifest_path}")


if __name__ == "__main__":
    main()
