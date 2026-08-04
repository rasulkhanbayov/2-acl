#!/usr/bin/env python3
"""
style_factor_bootstrap.py — per-factor lift with bootstrap CIs, pooled over
the three replicated instantiations (v4/v5/v6), now that library actually
varies (see main.tex Appendix~app:replication for why it didn't before).
"""
import json

import numpy as np

from analyze_e5b import (CORE_FACTORS, FAMILY_FACTORS, compute_factor_disagreement,
                          load_manifest, load_predictions)

DATASETS = ["v4", "v5", "v6"]
MODELS = ["7b", "3b", "internvl"]
N_BOOT = 3000
SEED = 42


def pooled_rates(factor):
    """Cross/within rate lists pooled across all 3 models x 3 instantiations."""
    cross_all, within_all = [], []
    for ds in DATASETS:
        manifest = load_manifest(f"data/rendeq_{ds}/manifest.jsonl")
        for m in MODELS:
            preds = load_predictions(f"results/{ds}_{m}/seed0_scored_full.jsonl")
            cross, within = compute_factor_disagreement(manifest, preds, factor)
            cross_all.extend(cross)
            within_all.extend(within)
    return np.array(cross_all), np.array(within_all)


def bootstrap_lift(cross, within, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    point = cross.mean() - within.mean()
    lifts = []
    for _ in range(n_boot):
        c_idx = rng.integers(0, len(cross), len(cross))
        w_idx = rng.integers(0, len(within), len(within))
        lifts.append(cross[c_idx].mean() - within[w_idx].mean())
    lo, hi = np.percentile(lifts, [2.5, 97.5])
    return point, float(lo), float(hi)


def main():
    all_factors = CORE_FACTORS.copy()
    fam_factors = set()
    for fam_f in FAMILY_FACTORS.values():
        fam_factors.update(fam_f)
    all_factors += sorted(fam_factors - set(CORE_FACTORS))

    results = []
    for factor in all_factors:
        cross, within = pooled_rates(factor)
        if len(cross) < 5:
            continue
        point, lo, hi = bootstrap_lift(cross, within)
        results.append((factor, point, lo, hi, len(cross)))

    results.sort(key=lambda x: -x[1])
    print(f"{'factor':20s} {'n':>6} {'lift':>8} {'95% CI':>18}")
    for factor, point, lo, hi, n in results:
        sig = "*" if (lo > 0 or hi < 0) else " "
        print(f"{factor:20s} {n:>6} {point:>+8.3f} [{lo:+.3f},{hi:+.3f}]{sig}")


if __name__ == "__main__":
    main()
