#!/usr/bin/env python3
"""
analyze_v2.py — v2 dataset E1 analysis with bootstrap CI and per-family breakdown.

Usage:
    python3 analyze_v2.py \
        --scored  /ephemeral/results/v2_qwen7b_scored.jsonl \
        --baselines /ephemeral/results/v2_qwen7b_baselines_seed0.jsonl

The scored file should contain ALL seeds (concatenated). Baselines from seed 0 only
(as per prior methodology — baselines are computed once and applied to all seeds).
"""
from __future__ import annotations
import argparse, json
import numpy as np
from collections import defaultdict
from typing import List, Optional

sys_import = __import__("sys")
sys_import.path.insert(0, __import__("os").path.dirname(__file__))
from rendereq_metrics import auroc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: str):
    with open(path) as f:
        return [json.loads(l) for l in f]


def _auroc_safe(scores, correct):
    paired = [(s, c) for s, c in zip(scores, correct) if s is not None]
    if not paired or len(set(c for _, c in paired)) < 2:
        return None
    s = np.array([p[0] for p in paired])
    c = np.array([p[1] for p in paired])
    return float(auroc(s, c))


def bootstrap_ci_diff(rea_scores, b1_scores, correct, n_boot=10000, seed=42):
    """Bootstrap 95% CI and one-sided p-value for AUROC(REA) - AUROC(B1)."""
    rng = np.random.RandomState(seed)
    rea = np.array(rea_scores, dtype=float)
    b1  = np.array(b1_scores,  dtype=float)
    cor = np.array(correct,    dtype=float)
    n   = len(cor)

    # Only use instances where both signals available
    mask = np.isfinite(rea) & np.isfinite(b1) & np.isfinite(cor)
    rea, b1, cor = rea[mask], b1[mask], cor[mask]
    n_valid = len(cor)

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
    p_one_sided = float(np.mean(diffs <= 0))  # fraction of boots where REA <= B1
    observed = float(np.mean(diffs))
    return observed, ci_lo, ci_hi, p_one_sided, n_valid


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyze(scored_path: str, baselines_path: Optional[str] = None):
    scored = load_jsonl(scored_path)
    print(f"[analyze] Loaded {len(scored)} scored records from {scored_path}")

    # Merge baselines if available
    baselines = {}
    if baselines_path:
        for rec in load_jsonl(baselines_path):
            baselines[rec["instance_id"]] = rec
        print(f"[analyze] Loaded baselines for {len(baselines)} instances")

    # Aggregate per instance across seeds (for multi-seed runs)
    # Group by instance_id
    by_instance = defaultdict(list)
    for r in scored:
        by_instance[r["instance_id"]].append(r)

    # Per-instance: average REA and single_acc across seeds; B1 from seed 0 (same as baselines)
    per_inst = []
    for iid, records in by_instance.items():
        reas = [r["rea"] for r in records if r.get("rea") is not None]
        saccs = [r["single_acc"] for r in records if r.get("single_acc") is not None]
        lps = [r["mean_token_logprob"] for r in records if r.get("mean_token_logprob") is not None]
        if not reas or not saccs:
            continue
        # Use binary correctness label (single_acc > 0.5) — same as score_predictions.py
        correct = float(np.mean(saccs) > 0.5)
        rea = float(np.mean(reas))
        b1 = float(np.mean(lps)) if lps else None

        rec0 = records[0]
        bl = baselines.get(iid, {})

        per_inst.append({
            "instance_id": iid,
            "family": rec0["family"],
            "correct": correct,
            "single_acc": float(np.mean(saccs)),
            "rea": rea,
            "b1": b1,
            "b2": bl.get("b2_verbalized_conf"),
            "b3": bl.get("b3_self_consistency"),
            "b4": bl.get("b4_khan_fu"),
            "b5": bl.get("b5_prompt_ensemble"),
        })

    n = len(per_inst)
    print(f"[analyze] {n} unique instances after aggregation")

    correct = [r["correct"] for r in per_inst]
    rea_scores = [r["rea"] for r in per_inst]
    b1_scores  = [r["b1"]  for r in per_inst]
    b2_scores  = [r["b2"]  for r in per_inst]
    b3_scores  = [r["b3"]  for r in per_inst]
    b4_scores  = [r["b4"]  for r in per_inst]
    b5_scores  = [r["b5"]  for r in per_inst]

    rea_auc = _auroc_safe(rea_scores, correct)
    b1_auc  = _auroc_safe(b1_scores,  correct)
    b2_auc  = _auroc_safe(b2_scores,  correct)
    b3_auc  = _auroc_safe(b3_scores,  correct)
    b4_auc  = _auroc_safe(b4_scores,  correct)
    b5_auc  = _auroc_safe(b5_scores,  correct)

    print(f"\n=== E1 COMPARISON TABLE (AUROC, N={n}) ===")
    signals = [
        ("REA",            rea_auc),
        ("B1 token_logprob", b1_auc),
        ("B3 self_consist", b3_auc),
        ("B5 prompt_ens",  b5_auc),
        ("B4 khan_fu",     b4_auc),
        ("B2 verbalized",  b2_auc),
    ]
    for name, auc in sorted(signals, key=lambda x: (x[1] or 0), reverse=True):
        marker = " <-- REA" if name == "REA" else ""
        val = f"{auc:.3f}" if auc is not None else " N/A"
        print(f"  {name:25s}: {val}{marker}")

    # Bootstrap CI
    if rea_auc is not None and b1_auc is not None:
        obs, ci_lo, ci_hi, p_one, n_valid = bootstrap_ci_diff(
            rea_scores, b1_scores, correct
        )
        print(f"\n  Bootstrap 95% CI (REA - B1): [{ci_lo:+.3f}, {ci_hi:+.3f}]")
        print(f"  Observed diff: {obs:+.3f}  one-sided p={p_one:.3f}  N={n_valid}")
        if ci_lo > 0:
            print("  [WIN CONDITION MET] CI fully excludes zero!")
        elif obs > 0:
            print("  [Directional PASS] positive but CI overlaps zero")
        else:
            print("  [FAIL] REA <= B1")

    # Per-family breakdown
    print(f"\n=== PER-FAMILY BREAKDOWN ===")
    families = sorted(set(r["family"] for r in per_inst))
    header = f"  {'Family':15s} {'n':>4} {'single':>6} {'RM%':>5} {'REA':>6} {'B1':>6} {'Winner':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for fam in families:
        recs = [r for r in per_inst if r["family"] == fam]
        n_fam = len(recs)
        fam_correct = [r["correct"] for r in recs]
        fam_rea     = [r["rea"] for r in recs]
        fam_b1      = [r["b1"] for r in recs]
        fam_sacc    = [r["single_acc"] for r in recs]

        if len(set(fam_correct)) < 2:
            print(f"  {fam:15s} {n_fam:>4}  single-class (excluded from AUROC)")
            continue

        fam_rea_auc = _auroc_safe(fam_rea, fam_correct)
        fam_b1_auc  = _auroc_safe(fam_b1,  fam_correct)
        mean_sacc = float(np.mean(fam_sacc)) if fam_sacc else float("nan")

        if fam_rea_auc is None or fam_b1_auc is None:
            winner = " N/A"
        elif fam_rea_auc > fam_b1_auc + 0.005:
            winner = " REA"
        elif fam_b1_auc > fam_rea_auc + 0.005:
            winner = " B1"
        else:
            winner = " tie"

        r_str = f"{fam_rea_auc:.3f}" if fam_rea_auc is not None else "  N/A"
        b_str = f"{fam_b1_auc:.3f}"  if fam_b1_auc  is not None else "  N/A"
        print(f"  {fam:15s} {n_fam:>4} {mean_sacc:>6.3f}      - {r_str:>6} {b_str:>6} {winner:>8}")

    # Overall summary stats
    all_rea  = [r["rea"]  for r in per_inst if r["rea"] is not None]
    all_sacc = [r["single_acc"] for r in per_inst if r["single_acc"] is not None]
    print(f"\n=== AGGREGATE STATS ===")
    print(f"  N instances (unique)  : {n}")
    print(f"  Mean REA              : {np.mean(all_rea):.3f}")
    print(f"  Mean single-render acc: {np.mean(all_sacc):.3f}")
    print(f"  Fraction REA=1.0      : {np.mean([r == 1.0 for r in all_rea]):.3f}")

    # Regime-B check
    print(f"\n=== REGIME-B CHECK ===")
    rea_arr = np.array(all_rea)
    cor_arr = np.array([r["correct"] for r in per_inst if r["rea"] is not None])
    deciles = np.percentile(rea_arr, np.arange(10, 110, 10))
    bins = np.digitize(rea_arr, deciles, right=True)
    for d in range(10):
        mask = bins == d
        if mask.sum() > 0:
            print(f"  REA decile {d+1:2d}: n={mask.sum():3d}  acc={cor_arr[mask].mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored",    required=True)
    ap.add_argument("--baselines", default=None)
    args = ap.parse_args()
    analyze(args.scored, args.baselines)
