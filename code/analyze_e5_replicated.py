#!/usr/bin/env python3
"""
analyze_e5_replicated.py — E5 K-ablation, corrected.

Fixes two bugs in the original analyze_e5.py / Appendix K-ablation table:
  1. Ground truth was the K=8x3-seed model-majority vote, not the exact
     programmatic answer key -- circular for a REA-AUROC computation, since
     REA measures agreement among K renders and the "ground truth" was the
     consensus of a superset of those same renders.
  2. The K=1/K=8 endpoints didn't match Table tab:e2 / Appendix per-model
     numbers because they came from a different (older, non-replicated) run.

This version subsamples the first K of each instance's 8 renders from the
three-instantiation replicated pool already used for tab:e1/tab:e2, scores
against the manifest's exact answer (already materialized as `truth` /
`correctness_per_render` by score_predictions.py), and reports cluster
(by instance) bootstrap CIs.

Usage:
    python3 analyze_e5_replicated.py --model 7b
    python3 analyze_e5_replicated.py --model 3b
    python3 analyze_e5_replicated.py --model internvl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from rendereq_metrics import (auroc, cluster_bootstrap_auroc_diff,
                               cluster_bootstrap_mean_diff, rm_categorical,
                               rm_numeric, is_correct)

UNPARSEABLE = "__UNPARSEABLE__"

DATASETS = ["v4", "v5", "v6"]
KS = [1, 2, 4, 8]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def rea_from_list(answers):
    answers = [a for a in answers if a is not None]
    if not answers:
        return None
    majority = Counter(answers).most_common(1)[0][0]
    return sum(1 for a in answers if a == majority) / len(answers)


def load_pool(model):
    """Load all three instantiations' scored records for one model."""
    records = []
    for ds in DATASETS:
        for r in load_jsonl(f"results/{ds}_{model}/seed0_scored_full.jsonl"):
            r["_cluster"] = f"{ds}:{r['instance_id']}"
            records.append(r)
    return records


def compute_k_stats(records, K):
    """
    AUROC target is fixed across all K: single_acc > 0.5 at the full K=8 budget,
    i.e. whether the majority of the model's own K=8 single-render answers matches
    the manifest's exact answer (same target score_predictions.py uses for the
    headline E1 AUROC). This is NOT recomputed per-K -- the ablation varies how
    much evidence the *predictor* (REA/RM) sees, not what counts as correct.
    Using a K-dependent consensus as its own target, as the original script did,
    makes REA-AUROC circular by construction.

    RM accuracy uses the real aggregation rule (rm_categorical/rm_numeric mode
    or median over the first K parsed answers, filtered for UNPARSEABLE), the
    same rule score_predictions.py uses for rm_pred/rm_correct -- not a
    majority-of-per-render-correctness proxy, which disagrees with the real RM
    prediction on about 6% of instances (ties and near-ties resolve differently).
    """
    rea_vals, rm_vals, single_vals, correct_vals, clusters = [], [], [], [], []
    for r in records:
        if r.get("single_acc") is None:
            continue
        target_correct = float(r["single_acc"] > 0.5)

        answers = (r.get("parsed_answers") or [])[:K]
        corrects = (r.get("correctness_per_render") or [])[:K]
        answers_full = [a for a in answers if a is not None]
        corrects = [c for c in corrects if c is not None]
        if not answers_full or not corrects:
            continue
        rea = rea_from_list(answers_full)
        if rea is None:
            continue

        parseable = [a for a in answers_full if a != UNPARSEABLE]
        numeric = r["answer_type"] == "numeric"
        rm_correct = 0.0
        if parseable:
            if numeric:
                try:
                    num_answers = [float(str(a).replace(",", "")) for a in parseable]
                    rm_pred = str(rm_numeric(num_answers))
                except (ValueError, TypeError):
                    rm_pred = UNPARSEABLE
            else:
                rm_pred = rm_categorical(parseable)
            if rm_pred != UNPARSEABLE:
                rm_correct = float(is_correct(rm_pred, r["truth"], numeric))

        # mean over the K renders used at this budget, i.e. expected accuracy
        # of paying for one render, marginalized over which render you get --
        # matches Table tab:e2's "single" column exactly at K=8.
        single = float(np.mean(corrects))

        rea_vals.append(rea)
        rm_vals.append(rm_correct)
        single_vals.append(single)
        correct_vals.append(target_correct)
        clusters.append(r["_cluster"])
    return (np.array(rea_vals), np.array(rm_vals), np.array(single_vals),
            np.array(correct_vals), clusters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["7b", "3b", "internvl"])
    args = ap.parse_args()

    records = load_pool(args.model)
    print(f"E5 K-ablation (replicated, exact ground truth): {args.model}  N={len(records)}")
    print(f"{'K':>4} {'cost':>5} {'single_acc':>11} {'rm_acc':>8} {'REA-AUROC':>10}")
    print("-" * 45)

    k_results = {}
    for K in KS:
        rea_a, rm_a, sing_a, corr_a, clusters = compute_k_stats(records, K)
        rea_auc = float(auroc(rea_a, corr_a)) if len(set(corr_a)) >= 2 else None
        rm_acc = float(rm_a.mean())
        sacc = float(sing_a.mean())
        auc_s = f"{rea_auc:.3f}" if rea_auc is not None else "  N/A"
        print(f"{K:>4} {K:>4}x {sacc:>11.3f} {rm_acc:>8.3f} {auc_s:>10}")
        k_results[K] = dict(rea_auroc=rea_auc, rm_acc=rm_acc, single_acc=sacc,
                             rea=rea_a, rm=rm_a, single=sing_a, correct=corr_a,
                             clusters=clusters)

    print()
    print("Marginal gain, K=8 vs K=2 (cluster bootstrap CI over instances):")
    k2, k8 = k_results[2], k_results[8]
    d_auc, lo_a, hi_a, p_a = cluster_bootstrap_auroc_diff(
        k8["clusters"], k8["rea"], k2["rea"], k8["correct"], n_boot=5000)
    d_rm, lo_r, hi_r, p_r = cluster_bootstrap_mean_diff(
        k8["clusters"], k8["rm"], k2["rm"], n_boot=5000)
    print(f"  dAUROC(8-2) = {d_auc:+.3f}  CI=[{lo_a:+.3f},{hi_a:+.3f}]  p={p_a:.4f}")
    print(f"  dRM(8-2)    = {d_rm:+.3f}  CI=[{lo_r:+.3f},{hi_r:+.3f}]  p={p_r:.4f}")


if __name__ == "__main__":
    main()
