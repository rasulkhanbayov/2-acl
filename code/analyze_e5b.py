#!/usr/bin/env python3
"""
analyze_e5b.py — E5 part (b): single-factor attribution.

For each style factor and each instance, computes the cross-level disagreement rate:
the fraction of render-pairs (i,j) where style[factor][i] != style[factor][j] AND
the parsed answers differ.

This measures "how much does changing factor X cause model disagreement?" using only
existing K=8×3-seed predictions — no new inference needed.

Reports per-factor mean disagreement rate ± std, averaged across instances and models.
Families where a factor is constant (e.g. bar_style only appears in bar) are handled
by computing per-factor averages only over instances where that factor has ≥2 levels.

Also computes within-level disagreement (same factor level but different renders) as
a baseline noise floor.

Usage:
    python3 analyze_e5b.py \
        --manifest /ephemeral/rendeq_data_v2/manifest.jsonl \
        --models "7B:/ephemeral/results/e1/e1_qwen7b_seed0_scored.jsonl" \
                 "3B:/ephemeral/results/v2_3b/seed0_scored.jsonl" \
                 "InternVL:/ephemeral/results/v2_internvl/seed0_scored.jsonl"
"""
from __future__ import annotations

import argparse
import json
import numpy as np
from collections import defaultdict
from itertools import combinations


CORE_FACTORS = [
    "library", "palette", "gridlines", "aspect_ratio",
    "font_scale", "tick_density", "theme",
]
FAMILY_FACTORS = {
    "bar":          ["bar_orient", "bar_sort", "bar_labels"],
    "grouped_bar":  ["bar_orient", "bar_sort", "bar_labels"],
    "stacked_bar":  ["bar_orient", "bar_sort", "stack_order"],
    "line":         ["line_style", "marker"],
    "scatter":      ["marker"],
    "pie":          ["pie_start_angle", "pie_explode"],
    "log_axis":     ["tick_density"],
}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_manifest(path):
    """Returns {instance_id: {family, renderings: [{style, image}]}}"""
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["instance_id"]] = {
                "family":     r["family"],
                "renderings": r["renderings"],
            }
    return out


def load_predictions(scored_path):
    """
    Returns {instance_id: [parsed_answer_per_render]} (K=8 answers in style order).
    Uses the first seed's scored file (K=8 per instance).
    """
    preds = {}
    for r in load_jsonl(scored_path):
        iid = r["instance_id"]
        preds[iid] = r.get("parsed_answers") or []
    return preds


def answers_differ(a, b):
    """True if two parsed answers are clearly different (not both UNPARSEABLE)."""
    UNPARSE = "__UNPARSEABLE__"
    if a == UNPARSE or b == UNPARSE or a is None or b is None:
        return None  # can't determine
    return a != b


def compute_factor_disagreement(manifest, preds, factor):
    """
    For each instance where `factor` has ≥2 distinct levels across its K renderings:
      - cross_disagree: fraction of pairs (i,j) where style[factor] differs AND answers differ
      - within_disagree: fraction of pairs (i,j) where style[factor] is same AND answers differ
    Returns (cross_rates, within_rates) as lists of per-instance floats.
    """
    cross_rates  = []
    within_rates = []

    for iid, info in manifest.items():
        if iid not in preds:
            continue
        renderings = info["renderings"]
        answers    = preds[iid]
        K = min(len(renderings), len(answers))
        if K < 2:
            continue

        # Build per-render (level, answer) pairs
        items = []
        for i in range(K):
            style = renderings[i].get("style", {})
            level = style.get(factor)
            ans   = answers[i] if i < len(answers) else None
            items.append((str(level) if level is not None else None, ans))

        # Check if factor actually varies
        levels = set(it[0] for it in items if it[0] is not None)
        if len(levels) < 2:
            continue

        # Cross-level pairs: factor levels differ
        cross_diffs, cross_total = 0, 0
        # Within-level pairs: factor levels same
        within_diffs, within_total = 0, 0

        for i, j in combinations(range(K), 2):
            lev_i, ans_i = items[i]
            lev_j, ans_j = items[j]
            diff = answers_differ(ans_i, ans_j)
            if diff is None:
                continue
            if lev_i != lev_j:
                cross_total += 1
                if diff:
                    cross_diffs += 1
            else:
                within_total += 1
                if diff:
                    within_diffs += 1

        if cross_total > 0:
            cross_rates.append(cross_diffs / cross_total)
        if within_total > 0:
            within_rates.append(within_diffs / within_total)

    return cross_rates, within_rates


def analyze_model(name, manifest, preds):
    all_factors = CORE_FACTORS.copy()
    # Add all family-specific factors seen in the manifest
    fam_factors = set()
    for fam_f in FAMILY_FACTORS.values():
        fam_factors.update(fam_f)
    all_factors += sorted(fam_factors - set(CORE_FACTORS))

    results = {}
    print(f"\n  {'Factor':20s} {'n_inst':>7} {'cross_disagree':>15} {'within_disagree':>16} {'lift':>7}")
    print("  " + "-" * 70)

    for factor in all_factors:
        cross, within = compute_factor_disagreement(manifest, preds, factor)
        if len(cross) < 5:
            continue
        c_mean = float(np.mean(cross))
        c_std  = float(np.std(cross))
        w_mean = float(np.mean(within)) if within else float("nan")
        w_std  = float(np.std(within))  if within else float("nan")
        lift   = c_mean - w_mean if within else float("nan")
        results[factor] = {
            "cross_mean":  c_mean,
            "cross_std":   c_std,
            "within_mean": w_mean,
            "within_std":  w_std,
            "lift":        lift,
            "n_inst":      len(cross),
        }
        lift_s = f"{lift:+.3f}" if not np.isnan(lift) else "   N/A"
        w_s    = f"{w_mean:.3f}" if not np.isnan(w_mean) else "  N/A"
        print(f"  {factor:20s} {len(cross):>7} {c_mean:>12.3f}±{c_std:.2f}  {w_s:>12}±{w_std:.2f}  {lift_s:>7}")

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--models",   nargs="+", required=True,
                    help="name:seed0_scored_path pairs")
    args = ap.parse_args()

    manifest = load_manifest(args.manifest)
    print(f"[e5b] Loaded manifest: {len(manifest)} instances")

    all_model_results = {}
    for spec in args.models:
        name, path = spec.split(":", 1)
        preds = load_predictions(path)
        print(f"\n{'='*70}")
        print(f"Model: {name}  (N={len(preds)} instances with predictions)")
        print(f"{'='*70}")
        res = analyze_model(name, manifest, preds)
        all_model_results[name] = res

    # Cross-model summary: rank factors by mean cross-disagree averaged across models
    print(f"\n{'='*70}")
    print("CROSS-MODEL FACTOR RANKING  (cross-level disagreement rate, averaged)")
    print(f"{'='*70}")

    # Collect all factors seen in any model
    all_factors_seen = set()
    for res in all_model_results.values():
        all_factors_seen.update(res.keys())

    model_names = list(all_model_results.keys())
    factor_avg = {}
    for factor in all_factors_seen:
        rates = [all_model_results[m][factor]["cross_mean"]
                 for m in model_names if factor in all_model_results[m]]
        if rates:
            factor_avg[factor] = float(np.mean(rates))

    ranked = sorted(factor_avg.items(), key=lambda x: -x[1])

    print(f"\n  {'#':>3}  {'Factor':20s} {'avg_cross':>11}", end="")
    for m in model_names:
        print(f"  {m:>10}", end="")
    print(f"  {'avg_lift':>9}")
    print("  " + "-" * (44 + 12 * len(model_names)))

    for rank, (factor, avg) in enumerate(ranked, 1):
        per_model = []
        per_lift  = []
        for m in model_names:
            v = all_model_results[m].get(factor, {}).get("cross_mean")
            per_model.append(f"{v:.3f}" if v is not None else "  N/A")
            l = all_model_results[m].get(factor, {}).get("lift")
            if l is not None and not np.isnan(l):
                per_lift.append(l)
        lift_avg = f"{np.mean(per_lift):+.3f}" if per_lift else "   N/A"
        print(f"  {rank:>3}  {factor:20s} {avg:>11.3f}", end="")
        for s in per_model:
            print(f"  {s:>10}", end="")
        print(f"  {lift_avg:>9}")

    print(f"\n  Notes:")
    print(f"  - cross_disagree: fraction of render-pairs where factor level differs AND answers differ")
    print(f"  - within_disagree: fraction of render-pairs where factor level is SAME AND answers differ (noise floor)")
    print(f"  - lift = cross - within: disagreement attributable specifically to that factor")
    print(f"  - N instances: only instances where factor has ≥2 distinct levels in K=8 renders")


if __name__ == "__main__":
    main()
