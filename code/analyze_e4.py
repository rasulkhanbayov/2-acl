#!/usr/bin/env python3
"""
analyze_e4.py — E4: calibration. ECE and reliability diagram data for REA vs baselines.

Signals are normalised to [0,1] before computing ECE so they are comparable.

Usage:
    python3 analyze_e4.py \
        --models "7B:/ephemeral/results/v2_qwen7b_e1_scored.jsonl:/ephemeral/results/v2_qwen7b_baselines_seed0.jsonl" \
                 "3B:/ephemeral/results/v2_3b/scored_all.jsonl:/ephemeral/results/v2_3b/baselines_seed0.jsonl" \
                 "InternVL:/ephemeral/results/v2_internvl/scored_all.jsonl:/ephemeral/results/v2_internvl/baselines_seed0.jsonl"
"""
from __future__ import annotations
import argparse, json
import numpy as np
from collections import defaultdict

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rendereq_metrics import ece, auroc, risk_coverage


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def normalize(scores):
    """Min-max normalise to [0,1], handle NaN."""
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


def load_model_data(scored_path, baselines_path):
    """Returns list of per-instance dicts with rea, b1-b5, correct."""
    scored_raw = load_jsonl(scored_path)
    baselines  = {r["instance_id"]: r for r in load_jsonl(baselines_path)}

    by_inst = defaultdict(list)
    for r in scored_raw:
        by_inst[r["instance_id"]].append(r)

    records = []
    for iid, recs in by_inst.items():
        reas  = [r["rea"]              for r in recs if r.get("rea")              is not None]
        saccs = [r["single_acc"]       for r in recs if r.get("single_acc")       is not None]
        lps   = [r["mean_token_logprob"] for r in recs if r.get("mean_token_logprob") is not None]
        if not reas or not saccs:
            continue
        correct = float(np.mean(saccs) > 0.5)
        bl = baselines.get(iid, {})
        records.append({
            "instance_id": iid,
            "family":      recs[0]["family"],
            "correct":     correct,
            "rea":         float(np.mean(reas)),
            "b1":          float(np.mean(lps)) if lps else None,
            "b2":          bl.get("b2_verbalized_conf"),
            "b3":          bl.get("b3_self_consistency"),
            "b4":          bl.get("b4_khan_fu"),
            "b5":          bl.get("b5_prompt_ensemble"),
        })
    return records


def reliability_bins(scores, correct, n_bins=10):
    """Return (bin_centres, mean_conf, mean_acc, counts) for reliability diagram."""
    s = normalize(scores)
    c = np.array(correct, dtype=float)
    valid = np.isfinite(s) & np.isfinite(c)
    s, c = s[valid], c[valid]
    bins = np.linspace(0, 1, n_bins + 1)
    centres, confs, accs, counts = [], [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (s >= lo) & (s <= hi) if i == n_bins-1 else (s >= lo) & (s < hi)
        if mask.sum() == 0:
            continue
        centres.append(0.5*(lo+hi))
        confs.append(float(s[mask].mean()))
        accs.append(float(c[mask].mean()))
        counts.append(int(mask.sum()))
    return centres, confs, accs, counts


def compute_ece(scores, correct, n_bins=10):
    s = normalize(scores)
    c = np.array(correct, dtype=float)
    valid = np.isfinite(s) & np.isfinite(c)
    if valid.sum() == 0:
        return None
    return float(ece(s[valid], c[valid].astype(int), n_bins))


def compute_auroc(scores, correct):
    s = np.array(scores, dtype=float)
    c = np.array(correct, dtype=float)
    valid = np.isfinite(s) & np.isfinite(c)
    if valid.sum() == 0 or len(set(c[valid])) < 2:
        return None
    return float(auroc(s[valid], c[valid]))


def compute_rc_auc(scores, correct):
    s = np.array(scores, dtype=float)
    c = np.array(correct, dtype=float)
    valid = np.isfinite(s) & np.isfinite(c)
    if valid.sum() == 0:
        return None
    _, _, rc_auc = risk_coverage(s[valid], c[valid])
    return float(rc_auc)


def analyze_model(name, records):
    correct = [r["correct"] for r in records]
    signals = {
        "REA":        [r["rea"] for r in records],
        "B1 token":   [r["b1"]  for r in records],
        "B2 verbal":  [r["b2"]  for r in records],
        "B3 self-SC": [r["b3"]  for r in records],
        "B4 Khan&Fu": [r["b4"]  for r in records],
        "B5 prompt":  [r["b5"]  for r in records],
    }

    print(f"\n{'='*65}")
    print(f"Model: {name}  (N={len(records)})")
    print(f"{'='*65}")
    print(f"  {'Signal':12s} {'AUROC':>7} {'RC-AUC':>7} {'ECE':>7}")
    print("  " + "-"*36)

    results = {}
    for sig_name, scores in signals.items():
        auc   = compute_auroc(scores, correct)
        rc    = compute_rc_auc(scores, correct)
        e     = compute_ece(scores, correct)
        marker = " <-- REA" if sig_name == "REA" else ""
        auc_s  = f"{auc:.3f}" if auc  is not None else "  N/A"
        rc_s   = f"{rc:.3f}"  if rc   is not None else "  N/A"
        e_s    = f"{e:.3f}"   if e    is not None else "  N/A"
        print(f"  {sig_name:12s} {auc_s:>7} {rc_s:>7} {e_s:>7}{marker}")
        results[sig_name] = {"auroc": auc, "rc_auc": rc, "ece": e}

    # Reliability diagram data for REA and B1 (main comparison)
    print(f"\n  Reliability bins (REA, normalised to [0,1]):")
    ctrs, confs, accs, cnts = reliability_bins(signals["REA"], correct)
    print(f"  {'bin':>6} {'conf':>6} {'acc':>6} {'n':>5}")
    for ctr, conf, acc, n in zip(ctrs, confs, accs, cnts):
        gap = acc - conf
        print(f"  {ctr:>6.2f} {conf:>6.3f} {acc:>6.3f} {n:>5}  gap={gap:+.3f}")

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="name:scored_path:baselines_path triples")
    args = ap.parse_args()

    all_model_results = []
    for spec in args.models:
        parts = spec.split(":", 2)
        name, scored_path, baselines_path = parts
        records = load_model_data(scored_path, baselines_path)
        print(f"[load] {name}: {len(records)} instances")
        res = analyze_model(name, records)
        all_model_results.append((name, res))

    # Cross-model ECE summary table
    print(f"\n{'='*65}")
    print(f"CROSS-MODEL ECE SUMMARY")
    print(f"{'='*65}")
    sig_names = ["REA", "B1 token", "B3 self-SC", "B5 prompt", "B2 verbal", "B4 Khan&Fu"]
    print(f"  {'Signal':12s}", end="")
    for name, _ in all_model_results:
        print(f"  {name:>10}", end="")
    print()
    print("  " + "-" * (14 + 12 * len(all_model_results)))
    for sig in sig_names:
        print(f"  {sig:12s}", end="")
        for _, res in all_model_results:
            e = res.get(sig, {}).get("ece")
            print(f"  {f'{e:.3f}' if e is not None else '   N/A':>10}", end="")
        print()

    print(f"\n  {'Signal':12s}", end="")
    for name, _ in all_model_results:
        print(f"  {name:>10}", end="")
    print("   (AUROC)")
    print("  " + "-" * (14 + 12 * len(all_model_results)))
    for sig in sig_names:
        print(f"  {sig:12s}", end="")
        for _, res in all_model_results:
            a = res.get(sig, {}).get("auroc")
            print(f"  {f'{a:.3f}' if a is not None else '   N/A':>10}", end="")
        print()


if __name__ == "__main__":
    main()
