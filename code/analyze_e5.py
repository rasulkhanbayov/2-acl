#!/usr/bin/env python3
"""
analyze_e5.py — E5: K ablation.

For each seed, subsample the first K renders from the per-seed scored file (K=8),
compute REA, RM, single-render acc, and REA AUROC.  Average across 3 seeds.

K in {1, 2, 4, 8}.  K=16 requires re-inference; not available.

Usage:
    python3 analyze_e5.py \
        --models "7B:/ephemeral/results/e1/e1_qwen7b_seed{}.jsonl_scored" \
                 "3B:/path_template" \
                 "InternVL:/path_template"

  Pass per-model specs as: name:s0_path:s1_path:s2_path
"""
from __future__ import annotations

import argparse
import json
import numpy as np
from collections import Counter

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rendereq_metrics import auroc


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def rea_from_list(answers):
    """Fraction matching majority (REA). None entries are excluded."""
    answers = [a for a in answers if a is not None]
    if not answers:
        return None
    majority = Counter(answers).most_common(1)[0][0]
    return sum(1 for a in answers if a == majority) / len(answers)


def majority_correct(corrects):
    """RM prediction: majority vote over per-render correctness booleans."""
    valid = [c for c in corrects if c is not None]
    if not valid:
        return None
    return float(np.mean(valid) > 0.5)


def compute_k_stats(scored_path, K, gt_correct):
    """
    For a single seed's scored file (K=8 per instance), subsample first K renders.
    gt_correct: {instance_id -> bool} — ground truth from K=24 majority vote.
    Returns lists: (rea_vals, rm_vals, single_vals, correct_vals) aligned per instance.
    """
    records = load_jsonl(scored_path)
    rea_vals, rm_vals, single_vals, correct_vals = [], [], [], []
    for r in records:
        iid = r["instance_id"]
        if iid not in gt_correct:
            continue
        answers  = (r.get("parsed_answers")        or [])[:K]
        corrects = (r.get("correctness_per_render") or [])[:K]
        # filter Nones
        answers  = [a for a in answers  if a is not None]
        corrects = [c for c in corrects if c is not None]
        if not answers or not corrects:
            continue
        rea   = rea_from_list(answers)
        rm    = majority_correct(corrects)
        single = float(corrects[0]) if corrects else None
        if rea is None or rm is None or single is None:
            continue
        rea_vals.append(rea)
        rm_vals.append(rm)
        single_vals.append(single)
        correct_vals.append(float(gt_correct[iid]))
    return (np.array(rea_vals), np.array(rm_vals),
            np.array(single_vals), np.array(correct_vals))


def build_gt(seed_paths):
    """
    Build per-instance ground truth by majority vote across all seeds at K=8.
    seed_paths: list of scored jsonl paths (one per seed).
    """
    by_inst = {}  # instance_id -> list of per-render correctness bools
    for path in seed_paths:
        for r in load_jsonl(path):
            iid = r["instance_id"]
            corr = [c for c in (r.get("correctness_per_render") or []) if c is not None]
            if iid not in by_inst:
                by_inst[iid] = []
            by_inst[iid].extend(corr)
    gt = {}
    for iid, corrs in by_inst.items():
        gt[iid] = bool(np.mean(corrs) > 0.5)
    return gt


def analyze_model(name, seed_paths):
    gt = build_gt(seed_paths)
    n_seeds = len(seed_paths)

    print(f"\n{'='*65}")
    print(f"E5 K-ablation: {name}  (N={len(gt)} instances, {n_seeds} seeds)")
    print(f"{'='*65}")
    print(f"  {'K':>4}  {'cost×':>6}  {'single_acc':>11} {'rm_acc':>8} {'REA-AUROC':>10}")
    print("  " + "-" * 50)

    k_results = {}

    for K in [1, 2, 4, 8]:
        # Average stats across seeds
        auc_per_seed, rm_per_seed, sa_per_seed = [], [], []

        for spath in seed_paths:
            rea_a, rm_a, sing_a, corr_a = compute_k_stats(spath, K, gt)
            if len(rea_a) == 0:
                continue
            if len(set(corr_a)) >= 2:
                auc_per_seed.append(float(auroc(rea_a, corr_a)))
            rm_per_seed.append(float(rm_a.mean()))
            sa_per_seed.append(float(sing_a.mean()))

        rea_auc = float(np.mean(auc_per_seed)) if auc_per_seed else None
        rm_acc  = float(np.mean(rm_per_seed))  if rm_per_seed  else None
        sacc    = float(np.mean(sa_per_seed))   if sa_per_seed  else None

        auc_s = f"{rea_auc:.3f}" if rea_auc is not None else "  N/A"
        rm_s  = f"{rm_acc:.3f}"  if rm_acc  is not None else "  N/A"
        sa_s  = f"{sacc:.3f}"    if sacc    is not None else "  N/A"
        print(f"  {K:>4}  {K:>6}×  {sa_s:>11} {rm_s:>8} {auc_s:>10}")

        k_results[K] = {"single_acc": sacc, "rm_acc": rm_acc,
                        "rea_auroc": rea_auc, "n": len(gt)}

    return k_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="name:seed0_path:seed1_path:seed2_path")
    args = ap.parse_args()

    all_results = {}
    for spec in args.models:
        parts = spec.split(":")
        name  = parts[0]
        paths = parts[1:]
        k_res = analyze_model(name, paths)
        all_results[name] = k_res

    models = list(all_results.keys())

    # Cross-model REA AUROC
    print(f"\n{'='*65}")
    print("CROSS-MODEL REA AUROC by K  (ground truth = K=8×3 majority vote)")
    print(f"{'='*65}")
    print(f"  {'K':>4}", end="")
    for m in models:
        print(f"  {m:>12}", end="")
    print()
    print("  " + "-" * (6 + 14 * len(models)))
    for K in [1, 2, 4, 8]:
        print(f"  {K:>4}", end="")
        for m in models:
            v = all_results[m].get(K, {}).get("rea_auroc")
            print(f"  {f'{v:.3f}' if v is not None else '   N/A':>12}", end="")
        print()

    # Cross-model RM accuracy
    print(f"\n{'='*65}")
    print("CROSS-MODEL RM accuracy by K")
    print(f"{'='*65}")
    print(f"  {'K':>4}", end="")
    for m in models:
        print(f"  {m:>12}", end="")
    print()
    print("  " + "-" * (6 + 14 * len(models)))
    for K in [1, 2, 4, 8]:
        print(f"  {K:>4}", end="")
        for m in models:
            v = all_results[m].get(K, {}).get("rm_acc")
            print(f"  {f'{v:.3f}' if v is not None else '   N/A':>12}", end="")
        print()

    # Marginal gains K=2 vs K=8
    print(f"\n{'='*65}")
    print("MARGINAL GAIN K=8 vs K=2: ΔAUROC and ΔRM")
    print(f"{'='*65}")
    print(f"  {'Model':>12}  {'ΔAUROC(8-2)':>12}  {'ΔRM(8-2)':>10}")
    print("  " + "-" * 40)
    for m in models:
        auc2 = all_results[m].get(2, {}).get("rea_auroc")
        auc8 = all_results[m].get(8, {}).get("rea_auroc")
        rm2  = all_results[m].get(2, {}).get("rm_acc")
        rm8  = all_results[m].get(8, {}).get("rm_acc")
        da = f"{auc8-auc2:+.3f}" if (auc8 is not None and auc2 is not None) else "  N/A"
        dr = f"{rm8-rm2:+.3f}"   if (rm8  is not None and rm2  is not None) else "  N/A"
        print(f"  {m:>12}  {da:>12}  {dr:>10}")

    print(f"\n  Notes:")
    print(f"  - K=1: REA = 1.0 for all instances → AUROC degenerate (0.5).")
    print(f"  - K=16 requires re-inference; not reported here.")
    print(f"  - Cost proportional to K (one VLM forward pass per render).")


if __name__ == "__main__":
    main()
