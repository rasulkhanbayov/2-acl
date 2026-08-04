#!/usr/bin/env python3
"""
analyze_pooled.py — Pool scored.jsonl files from multiple models and compute
                    joint bootstrap CI for AUROC(REA) - AUROC(B1).

Usage:
    python3 analyze_pooled.py \
        --models "7B:/ephemeral/results/v2_qwen7b_e1_scored.jsonl" \
                 "3B:/ephemeral/results/v2_3b/scored_all.jsonl" \
                 "InternVL:/ephemeral/results/v2_internvl/scored_all.jsonl"

Each scored file is the output of score_predictions.py (one record per instance,
multiple seeds already merged). Fields required: instance_id, family, rea,
mean_token_logprob, single_acc.
"""
from __future__ import annotations
import argparse, json
import numpy as np
from collections import defaultdict

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rendereq_metrics import auroc


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def _auroc_safe(scores, correct):
    paired = [(s, c) for s, c in zip(scores, correct)
              if s is not None and np.isfinite(float(s))]
    if not paired or len(set(c for _, c in paired)) < 2:
        return None
    s = np.array([p[0] for p in paired])
    c = np.array([p[1] for p in paired])
    return float(auroc(s, c))


def bootstrap_ci_diff(rea_scores, b1_scores, correct, n_boot=10000, seed=42):
    rng = np.random.RandomState(seed)
    rea = np.array(rea_scores, dtype=float)
    b1  = np.array(b1_scores,  dtype=float)
    cor = np.array(correct,    dtype=float)
    mask = np.isfinite(rea) & np.isfinite(b1) & np.isfinite(cor)
    rea, b1, cor = rea[mask], b1[mask], cor[mask]
    n_valid = int(mask.sum())

    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n_valid, n_valid)
        r_boot = _auroc_safe(rea[idx], cor[idx])
        b_boot = _auroc_safe(b1[idx], cor[idx])
        if r_boot is not None and b_boot is not None:
            diffs.append(r_boot - b_boot)

    diffs = np.array(diffs)
    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    p_one = float(np.mean(diffs <= 0))
    obs   = float(np.mean(diffs))
    return obs, ci_lo, ci_hi, p_one, n_valid


def load_model_records(model_name, path):
    """Load scored.jsonl from score_predictions.py, return per-instance dicts."""
    raw = load_jsonl(path)
    # score_predictions.py outputs one record per instance_id × seed combination
    # (with rea, single_acc, mean_token_logprob). Aggregate across seeds.
    by_inst = defaultdict(list)
    for r in raw:
        by_inst[r["instance_id"]].append(r)

    records = []
    for iid, recs in by_inst.items():
        reas  = [r["rea"] for r in recs if r.get("rea") is not None]
        saccs = [r["single_acc"] for r in recs if r.get("single_acc") is not None]
        lps   = [r["mean_token_logprob"] for r in recs if r.get("mean_token_logprob") is not None]
        if not reas or not saccs:
            continue
        records.append({
            "model":       model_name,
            "instance_id": iid,
            "family":      recs[0]["family"],
            "rea":         float(np.mean(reas)),
            "b1":          float(np.mean(lps)) if lps else float("nan"),
            "single_acc":  float(np.mean(saccs)),
            "correct":     float(np.mean(saccs) > 0.5),
        })
    return records


def print_model_summary(name, records):
    rea_scores = [r["rea"] for r in records]
    b1_scores  = [r["b1"]  for r in records]
    correct    = [r["correct"] for r in records]
    n = len(records)

    rea_auc = _auroc_safe(rea_scores, correct)
    b1_auc  = _auroc_safe(b1_scores,  correct)
    mean_sacc = float(np.mean([r["single_acc"] for r in records]))

    obs, ci_lo, ci_hi, p_one, n_valid = bootstrap_ci_diff(rea_scores, b1_scores, correct)
    win = "[WIN]" if ci_lo > 0 else ("[DIR]" if obs > 0 else "[FAIL]")
    print(f"  {name:12s} N={n:4d}  REA={rea_auc:.3f}  B1={b1_auc:.3f}  "
          f"diff={obs:+.3f} CI=[{ci_lo:+.3f},{ci_hi:+.3f}] p={p_one:.3f}  single={mean_sacc:.3f}  {win}")


def per_family_table(all_records):
    families = sorted(set(r["family"] for r in all_records))
    print(f"\n  {'Family':15s} {'n':>5} {'REA':>6} {'B1':>6} {'Winner':>8}")
    print("  " + "-" * 50)
    for fam in families:
        recs = [r for r in all_records if r["family"] == fam]
        n_fam = len(recs)
        fam_correct = [r["correct"] for r in recs]
        if len(set(fam_correct)) < 2:
            print(f"  {fam:15s} {n_fam:>5}  single-class (excluded)")
            continue
        fam_rea = _auroc_safe([r["rea"] for r in recs], fam_correct)
        fam_b1  = _auroc_safe([r["b1"]  for r in recs], fam_correct)
        if fam_rea is None or fam_b1 is None:
            winner = " N/A"
        elif fam_rea > fam_b1 + 0.005:
            winner = " REA"
        elif fam_b1 > fam_rea + 0.005:
            winner = " B1"
        else:
            winner = " tie"
        r_str = f"{fam_rea:.3f}" if fam_rea is not None else "  N/A"
        b_str = f"{fam_b1:.3f}"  if fam_b1  is not None else "  N/A"
        print(f"  {fam:15s} {n_fam:>5} {r_str:>6} {b_str:>6} {winner:>8}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="name:path pairs, e.g. 7B:/path/scored.jsonl")
    args = ap.parse_args()

    model_records = []
    for spec in args.models:
        name, path = spec.split(":", 1)
        recs = load_model_records(name, path)
        model_records.append((name, recs))
        print(f"[load] {name}: {len(recs)} instances from {path}")

    print("\n=== PER-MODEL SUMMARY ===")
    for name, recs in model_records:
        print_model_summary(name, recs)

    # Pooled
    all_records = [r for _, recs in model_records for r in recs]
    n_total = len(all_records)
    all_rea = [r["rea"] for r in all_records]
    all_b1  = [r["b1"]  for r in all_records]
    all_cor = [r["correct"] for r in all_records]

    pool_rea = _auroc_safe(all_rea, all_cor)
    pool_b1  = _auroc_safe(all_b1,  all_cor)
    obs, ci_lo, ci_hi, p_one, n_valid = bootstrap_ci_diff(all_rea, all_b1, all_cor)

    print(f"\n=== POOLED ({n_total} instances across {len(model_records)} models) ===")
    print(f"  REA AUROC  : {pool_rea:.3f}")
    print(f"  B1  AUROC  : {pool_b1:.3f}")
    print(f"  Diff (obs) : {obs:+.3f}")
    print(f"  95%% CI    : [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print(f"  one-sided p: {p_one:.4f}  (N={n_valid})")
    if ci_lo > 0:
        print("  [WIN CONDITION MET] Pooled CI fully excludes zero!")
    elif obs > 0:
        print("  [Directional PASS] positive but CI overlaps zero")
    else:
        print("  [FAIL] Pooled REA <= B1")

    # Per-family pooled
    print("\n=== POOLED PER-FAMILY BREAKDOWN ===")
    per_family_table(all_records)

    # Regime-B check (pooled)
    rea_arr = np.array(all_rea)
    cor_arr = np.array(all_cor)
    valid = np.isfinite(rea_arr)
    rea_v = rea_arr[valid]; cor_v = cor_arr[valid]
    deciles = np.percentile(rea_v, np.arange(10, 110, 10))
    bins = np.digitize(rea_v, deciles, right=True)
    print(f"\n=== POOLED REGIME-B CHECK ===")
    for d in range(10):
        m = bins == d
        if m.sum() > 0:
            print(f"  REA decile {d+1:2d}: n={m.sum():4d}  acc={cor_v[m].mean():.3f}")


if __name__ == "__main__":
    main()
