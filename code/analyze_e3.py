#!/usr/bin/env python3
"""
analyze_e3.py — Summarize E3 results across models.

Usage:
    python3 analyze_e3.py \
        --models "7B:/ephemeral/results/e3/v2_qwen7b_e3.jsonl" \
                 "3B:/ephemeral/results/e3/v2_qwen3b_e3.jsonl" \
                 "InternVL:/ephemeral/results/e3/v2_internvl_e3.jsonl"
"""
from __future__ import annotations
import argparse, json
import numpy as np
from collections import Counter


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def summarize_model(name, records):
    n = len(records)
    classes = Counter(r["error_class"] for r in records)

    n_correct = classes.get("correct", 0)
    n_percept = classes.get("perception", 0)
    n_reason  = classes.get("reasoning", 0)
    n_other   = n - n_correct - n_percept - n_reason

    print(f"\n{'='*60}")
    print(f"Model: {name}  (N={n})")
    print(f"{'='*60}")
    print(f"  correct    : {n_correct:4d}  ({100*n_correct/n:.1f}%)")
    print(f"  perception : {n_percept:4d}  ({100*n_percept/n:.1f}%)")
    print(f"  reasoning  : {n_reason:4d}  ({100*n_reason/n:.1f}%)")
    if n_other:
        print(f"  other/unparseable: {n_other:4d}  ({100*n_other/n:.1f}%)")

    # RM repair
    print(f"\n  RM repair by error class:")
    print(f"  {'Class':20s} {'n':>4} {'rm_acc':>8} {'repair':>8}")
    print("  " + "-" * 44)
    for cls in ["correct", "perception", "reasoning"]:
        recs = [r for r in records if r["error_class"] == cls]
        if not recs:
            continue
        rm_vals = [r["rm_correct"] for r in recs if r.get("rm_correct") is not None]
        sc_vals = [r["single_correct"] for r in recs]
        rm = np.mean(rm_vals) if rm_vals else float("nan")
        sc = np.mean(sc_vals)
        print(f"  {cls:20s} {len(recs):>4} {rm:>8.3f} {rm-sc:>+8.3f}")

    # Per-family
    print(f"\n  Per-family split:")
    print(f"  {'Family':15s} {'n':>4} {'%correct':>9} {'%percept':>9} {'%reason':>9} {'rm_P':>7} {'rm_R':>7}")
    print("  " + "-" * 68)
    families = sorted(set(r["family"] for r in records))
    for fam in families:
        recs = [r for r in records if r["family"] == fam]
        nf = len(recs)
        nc = sum(1 for r in recs if r["error_class"] == "correct")
        np_ = sum(1 for r in recs if r["error_class"] == "perception")
        nr = sum(1 for r in recs if r["error_class"] == "reasoning")
        p_recs = [r for r in recs if r["error_class"] == "perception"]
        r_recs = [r for r in recs if r["error_class"] == "reasoning"]
        sc_avg = np.mean([r["single_correct"] for r in recs])
        rm_p = np.mean([r["rm_correct"] for r in p_recs if r.get("rm_correct") is not None]) if p_recs else float("nan")
        rm_r = np.mean([r["rm_correct"] for r in r_recs if r.get("rm_correct") is not None]) if r_recs else float("nan")
        rep_p = rm_p - sum(r["single_correct"] for r in p_recs)/len(p_recs) if p_recs else float("nan")
        rep_r = rm_r - sum(r["single_correct"] for r in r_recs)/len(r_recs) if r_recs else float("nan")
        print(f"  {fam:15s} {nf:>4} {nc/nf:>9.2f} {np_/nf:>9.2f} {nr/nf:>9.2f} {rep_p:>+7.3f} {rep_r:>+7.3f}")

    return {"name": name, "n": n, "n_correct": n_correct, "n_percept": n_percept, "n_reason": n_reason}


def pooled_summary(all_records_by_model):
    all_records = [r for _, recs in all_records_by_model for r in recs]
    n = len(all_records)
    classes = Counter(r["error_class"] for r in all_records)

    print(f"\n{'='*60}")
    print(f"POOLED ({len(all_records_by_model)} models, N={n})")
    print(f"{'='*60}")

    n_correct = classes.get("correct", 0)
    n_percept = classes.get("perception", 0)
    n_reason  = classes.get("reasoning", 0)
    print(f"  correct    : {n_correct:4d}  ({100*n_correct/n:.1f}%)")
    print(f"  perception : {n_percept:4d}  ({100*n_percept/n:.1f}%)")
    print(f"  reasoning  : {n_reason:4d}  ({100*n_reason/n:.1f}%)")

    print(f"\n  RM repair by error class (pooled):")
    for cls in ["correct", "perception", "reasoning"]:
        recs = [r for r in all_records if r["error_class"] == cls]
        if not recs:
            continue
        rm_vals = [r["rm_correct"] for r in recs if r.get("rm_correct") is not None]
        sc_vals = [r["single_correct"] for r in recs]
        rm = np.mean(rm_vals) if rm_vals else float("nan")
        sc = np.mean(sc_vals)
        print(f"  {cls:20s} n={len(recs):4d}  rm={rm:.3f}  repair={rm-sc:+.3f}")

    # Key claim check
    p_recs = [r for r in all_records if r["error_class"] == "perception"]
    r_recs = [r for r in all_records if r["error_class"] == "reasoning"]
    if p_recs and r_recs:
        rm_p = np.mean([r["rm_correct"] for r in p_recs if r.get("rm_correct") is not None])
        rm_r = np.mean([r["rm_correct"] for r in r_recs if r.get("rm_correct") is not None])
        sc_p = np.mean([r["single_correct"] for r in p_recs])
        sc_r = np.mean([r["single_correct"] for r in r_recs])
        rep_p = rm_p - sc_p
        rep_r = rm_r - sc_r
        print(f"\n  KEY CLAIM: RM repairs perception > reasoning?")
        print(f"  Perception repair: {rep_p:+.3f}  Reasoning repair: {rep_r:+.3f}")
        if rep_p > rep_r:
            print("  [SUPPORTED] RM preferentially repairs perception errors")
        else:
            print("  [NOT SUPPORTED] RM does not preferentially repair perception errors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="name:path pairs e.g. 7B:/path/e3.jsonl")
    args = ap.parse_args()

    all_records_by_model = []
    summaries = []
    for spec in args.models:
        name, path = spec.split(":", 1)
        records = load_jsonl(path)
        print(f"[load] {name}: {len(records)} records from {path}")
        s = summarize_model(name, records)
        summaries.append(s)
        all_records_by_model.append((name, records))

    if len(all_records_by_model) > 1:
        pooled_summary(all_records_by_model)

    print(f"\n=== CROSS-MODEL SUMMARY ===")
    print(f"  {'Model':12s} {'%correct':>9} {'%percept':>9} {'%reason':>9}")
    print("  " + "-" * 44)
    for s in summaries:
        n = s["n"]
        print(f"  {s['name']:12s} {100*s['n_correct']/n:>9.1f} {100*s['n_percept']/n:>9.1f} {100*s['n_reason']/n:>9.1f}")


if __name__ == "__main__":
    main()
