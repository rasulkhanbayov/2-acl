#!/usr/bin/env python3
"""
analyze_e4_replicated.py — E4 calibration (ECE, AUROC), pooled over the three
independently generated RENDEQ instantiations, with cluster (by instance)
bootstrap CIs on ECE.

The original analyze_e4.py ran on a single instantiation and predates the P3
reversal; this version re-runs it on the same v4/v5/v6 pool used for every
other headline table in the replicated draft.

Usage:
    python3 analyze_e4_replicated.py --model 7b
    python3 analyze_e4_replicated.py --model 3b
    python3 analyze_e4_replicated.py --model internvl
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from rendereq_metrics import ece, auroc

DATASETS = ["v4", "v5", "v6"]
N_BOOT = 5000
SEED = 42


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def normalize(scores):
    s = np.array(scores, dtype=float)
    valid = np.isfinite(s)
    if valid.sum() == 0:
        return s
    lo, hi = s[valid].min(), s[valid].max()
    if hi == lo:
        s[valid] = 0.5
    else:
        s[valid] = (s[valid] - lo) / (hi - lo)
    return s


def load_pool(model):
    records = []
    for ds in DATASETS:
        for r in load_jsonl(f"results/{ds}_{model}/seed0_scored_full.jsonl"):
            if r.get("rea") is None or r.get("single_acc") is None:
                continue
            records.append({
                "cluster": f"{ds}:{r['instance_id']}",
                "family": r["family"],
                "correct": float(r["single_acc"] > 0.5),
                "rea": r["rea"],
                "b1": r.get("mean_token_logprob"),
                "b2": r.get("b2_verbalized_conf"),
                "b3": r.get("b3_self_consistency"),
                "b4": r.get("b4_khan_fu"),
                "b5": r.get("b5_prompt_ensemble"),
            })
    return records


def compute_auroc(scores, correct):
    s = np.array(scores, dtype=float)
    c = np.array(correct, dtype=float)
    valid = np.isfinite(s) & np.isfinite(c)
    if valid.sum() == 0 or len(set(c[valid])) < 2:
        return None
    return float(auroc(s[valid], c[valid]))


def compute_ece(scores, correct):
    s = normalize(scores)
    c = np.array(correct, dtype=float)
    valid = np.isfinite(s) & np.isfinite(c)
    if valid.sum() == 0:
        return None
    return float(ece(s[valid], c[valid].astype(int)))


def cluster_bootstrap_ece(scores, correct, clusters, n_boot=N_BOOT, seed=SEED):
    """Bootstrap CI for ECE, resampling by instance cluster (not row)."""
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=float)
    clusters = np.asarray(clusters)
    unique = np.unique(clusters)
    idx_by_cluster = {u: np.where(clusters == u)[0] for u in unique}
    point = compute_ece(scores, correct)
    boots = []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idxs = np.concatenate([idx_by_cluster[u] for u in sampled])
        e = compute_ece(scores[idxs], correct[idxs])
        if e is not None:
            boots.append(e)
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def reliability_bins(scores, correct, n_bins=10):
    s = normalize(scores)
    c = np.array(correct, dtype=float)
    valid = np.isfinite(s) & np.isfinite(c)
    s, c = s[valid], c[valid]
    bins = np.linspace(0, 1, n_bins + 1)
    centres, accs, counts = [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (s >= lo) & (s <= hi) if i == n_bins - 1 else (s >= lo) & (s < hi)
        if mask.sum() == 0:
            continue
        centres.append(0.5 * (lo + hi))
        accs.append(float(c[mask].mean()))
        counts.append(int(mask.sum()))
    return centres, accs, counts


def analyze_model(name, records):
    correct = [r["correct"] for r in records]
    clusters = [r["cluster"] for r in records]
    signals = {
        "REA": [r["rea"] for r in records],
        "B1 token": [r["b1"] for r in records],
        "B2 verbal": [r["b2"] for r in records],
        "B3 self-SC": [r["b3"] for r in records],
        "B4 Khan&Fu": [r["b4"] for r in records],
        "B5 prompt": [r["b5"] for r in records],
    }

    print(f"\n{'='*70}")
    print(f"Model: {name}  (N={len(records)}, pooled over {DATASETS})")
    print(f"{'='*70}")
    print(f"  {'Signal':12s} {'AUROC':>7} {'ECE':>7} {'ECE 95% CI':>18}")
    print("  " + "-" * 50)

    results = {}
    for sig_name, scores in signals.items():
        auc = compute_auroc(scores, correct)
        point, lo, hi = cluster_bootstrap_ece(scores, correct, clusters)
        marker = " <-- REA" if sig_name == "REA" else ""
        auc_s = f"{auc:.3f}" if auc is not None else "  N/A"
        e_s = f"{point:.3f}" if point is not None else "  N/A"
        ci_s = f"[{lo:.3f},{hi:.3f}]" if point is not None else "N/A"
        print(f"  {sig_name:12s} {auc_s:>7} {e_s:>7} {ci_s:>18}{marker}")
        results[sig_name] = {"auroc": auc, "ece": point, "ece_ci": (lo, hi)}

    print(f"\n  Reliability bins (REA, normalised, 10 bins, N={len(records)}):")
    ctrs, accs, cnts = reliability_bins(signals["REA"], correct)
    print(f"  {'centre':>7} {'acc':>6} {'n':>5}")
    for ctr, acc, n in zip(ctrs, accs, cnts):
        print(f"  {ctr:>7.2f} {acc:>6.3f} {n:>5}")
    implied_acc = sum(a * n for a, n in zip(accs, cnts)) / sum(cnts)
    print(f"  implied overall accuracy from bins: {implied_acc:.3f}  (target mean: {np.mean(correct):.3f})")

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["7b", "3b", "internvl"])
    args = ap.parse_args()
    records = load_pool(args.model)
    analyze_model(args.model, records)


if __name__ == "__main__":
    main()
