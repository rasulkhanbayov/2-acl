#!/usr/bin/env python3
"""
analyze_e6.py — E6: evaluate fine-tuned model vs base model.

Compares e6_predictions.jsonl (fine-tuned) against the base model's
v2_qwen7b_seed0_scored.jsonl on:
  - Single-render accuracy
  - RM accuracy
  - REA AUROC
  - Per-family breakdown

Split: train families (bar, grouped_bar, stacked_bar, line, scatter)
       vs hold-out families (pie, log_axis)

Usage:
    python3 analyze_e6.py \
        --e6-preds   /ephemeral/results/e6/e6_predictions.jsonl \
        --base-scored /ephemeral/results/v2_qwen7b_seed0_scored.jsonl \
        --manifest   /ephemeral/rendeq_data_v2/manifest.jsonl
"""
from __future__ import annotations

import argparse
import json
import numpy as np
from collections import Counter, defaultdict

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rendereq_metrics import auroc

UNPARSEABLE      = "__UNPARSEABLE__"
TAU              = 0.05
HOLD_OUT_FAMILIES = {"pie", "log_axis"}
TRAIN_FAMILIES    = {"bar", "grouped_bar", "stacked_bar", "line", "scatter"}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_manifest(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["instance_id"]] = r
    return out


def is_correct(parsed, truth_value, answer_type):
    if parsed == UNPARSEABLE or parsed is None:
        return None
    if answer_type == "categorical":
        return str(parsed).strip().lower() == str(truth_value).strip().lower()
    try:
        p = float(str(parsed).replace(",", ""))
        t = float(truth_value)
        if abs(t) < 1e-9:
            return abs(p - t) < 1e-6
        return abs(p - t) / abs(t) <= TAU
    except (ValueError, TypeError):
        return None


def score_e6_predictions(preds, manifest):
    """
    Group e6 predictions by instance_id, compute per-instance:
    REA, RM, single_acc, correct (majority-vote ground truth using manifest answer).
    """
    by_inst = defaultdict(list)
    for r in preds:
        by_inst[r["instance_id"]].append(r)

    records = []
    for iid, recs in by_inst.items():
        if iid not in manifest:
            continue
        inst    = manifest[iid]
        truth   = inst["answer"]["value"]
        atype   = inst["answer"]["answer_type"]
        family  = inst["family"]

        answers  = [r["parsed_answer"] for r in recs]
        parseable = [a for a in answers if a and a != UNPARSEABLE]
        corrects  = [is_correct(a, truth, atype) for a in answers]
        corrects  = [c for c in corrects if c is not None]

        if not corrects:
            continue

        # REA
        if len(parseable) < 2:
            rea = None
        else:
            majority = Counter(parseable).most_common(1)[0][0]
            rea = sum(1 for a in parseable if a == majority) / len(parseable)

        single_acc = float(corrects[0]) if corrects else None
        rm_correct = float(np.mean(corrects) > 0.5)
        correct    = rm_correct  # use majority-vote as ground truth

        records.append({
            "instance_id": iid,
            "family":      family,
            "split":       "holdout" if family in HOLD_OUT_FAMILIES else "train",
            "rea":         rea,
            "single_acc":  single_acc,
            "rm_correct":  rm_correct,
            "correct":     correct,
        })
    return records


def load_base_records(scored_path, manifest):
    """Load base model results into same format."""
    records = []
    for r in load_jsonl(scored_path):
        iid    = r["instance_id"]
        family = r["family"]
        records.append({
            "instance_id": iid,
            "family":      family,
            "split":       "holdout" if family in HOLD_OUT_FAMILIES else "train",
            "rea":         r.get("rea"),
            "single_acc":  r.get("single_acc"),
            "rm_correct":  float(r.get("rm_correct", 0)),
            "correct":     float((r.get("single_acc") or 0) > 0.5),
        })
    return records


def summarize(records, label):
    split_names = ["train", "holdout", "all"]
    print(f"\n  {label}:")
    print(f"  {'Split':10s} {'n':>5} {'single_acc':>11} {'rm_acc':>8} {'REA-AUROC':>10}")
    print("  " + "-"*48)

    results = {}
    for split in split_names:
        if split == "all":
            recs = records
        else:
            recs = [r for r in records if r["split"] == split]
        if not recs:
            continue

        sa   = np.mean([r["single_acc"]  for r in recs if r["single_acc"] is not None])
        rm   = np.mean([r["rm_correct"]  for r in recs])
        reas = np.array([r["rea"]        for r in recs if r["rea"] is not None])
        cors = np.array([r["correct"]    for r in recs if r["rea"] is not None])

        if len(set(cors)) >= 2 and len(reas) > 0:
            auc = float(auroc(reas, cors))
        else:
            auc = None

        auc_s = f"{auc:.3f}" if auc is not None else "  N/A"
        print(f"  {split:10s} {len(recs):>5} {sa:>11.3f} {rm:>8.3f} {auc_s:>10}")
        results[split] = {"single_acc": sa, "rm_acc": rm, "rea_auroc": auc, "n": len(recs)}
    return results


def per_family(records, label):
    print(f"\n  {label} — per family:")
    print(f"  {'Family':15s} {'n':>4} {'single':>8} {'rm':>6} {'REA-AUROC':>10} {'split':>8}")
    print("  " + "-"*56)
    families = sorted(set(r["family"] for r in records))
    for fam in families:
        recs = [r for r in records if r["family"] == fam]
        split = recs[0]["split"]
        sa = np.mean([r["single_acc"] for r in recs if r["single_acc"] is not None])
        rm = np.mean([r["rm_correct"] for r in recs])
        reas = np.array([r["rea"] for r in recs if r["rea"] is not None])
        cors = np.array([r["correct"] for r in recs if r["rea"] is not None])
        if len(set(cors)) >= 2 and len(reas) > 0:
            auc = float(auroc(reas, cors))
        else:
            auc = None
        auc_s = f"{auc:.3f}" if auc is not None else "  N/A"
        print(f"  {fam:15s} {len(recs):>4} {sa:>8.3f} {rm:>6.3f} {auc_s:>10} {split:>8}")


def delta_table(base_res, ft_res):
    print(f"\n  DELTA (fine-tuned - base):")
    print(f"  {'Split':10s} {'Δsingle':>9} {'Δrm':>7} {'ΔAUROC':>8}")
    print("  " + "-"*38)
    for split in ["train", "holdout", "all"]:
        b = base_res.get(split, {})
        f = ft_res.get(split, {})
        if not b or not f:
            continue
        ds  = f["single_acc"]  - b["single_acc"]
        dr  = f["rm_acc"]      - b["rm_acc"]
        dau = (f["rea_auroc"] - b["rea_auroc"]) if (f.get("rea_auroc") and b.get("rea_auroc")) else None
        dau_s = f"{dau:+.3f}" if dau is not None else "   N/A"
        print(f"  {split:10s} {ds:>+9.3f} {dr:>+7.3f} {dau_s:>8}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e6-preds",    required=True)
    ap.add_argument("--base-scored", required=True)
    ap.add_argument("--manifest",    required=True)
    args = ap.parse_args()

    manifest  = load_manifest(args.manifest)
    e6_preds  = load_jsonl(args.e6_preds)
    print(f"[e6-analyze] e6 predictions: {len(e6_preds)} rows")

    e6_recs   = score_e6_predictions(e6_preds, manifest)
    base_recs = load_base_records(args.base_scored, manifest)

    print(f"[e6-analyze] e6 instances scored: {len(e6_recs)}")
    print(f"[e6-analyze] base instances: {len(base_recs)}")

    print(f"\n{'='*60}")
    print("E6: FINE-TUNED vs BASE  (Qwen2.5-VL-7B, LoRA r=8, 3 epochs)")
    print(f"{'='*60}")
    print(f"  Train families: {sorted(TRAIN_FAMILIES)}")
    print(f"  Hold-out families: {sorted(HOLD_OUT_FAMILIES)}")

    base_res = summarize(base_recs, "BASE (pre-fine-tuning)")
    ft_res   = summarize(e6_recs,   "FINE-TUNED")
    delta_table(base_res, ft_res)

    print(f"\n{'='*60}")
    per_family(base_recs, "BASE")
    print()
    per_family(e6_recs, "FINE-TUNED")


if __name__ == "__main__":
    main()
