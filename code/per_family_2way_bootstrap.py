#!/usr/bin/env python3
"""
per_family_2way_bootstrap.py — per-family REA-vs-B1 AUROC with a two-way
cluster bootstrap.

Each family's n=450 pooled observations come from 3 models x 3 instantiations
x 50 instances. Both "model" and "instance" (nested within instantiation)
repeat within a family's pool, so a naive one-way bootstrap over the 450 rows
understates variance. This resamples models (3, with replacement) and,
independently, instances within each instantiation (50, with replacement,
per instantiation), then recomputes each family's AUROC on the resulting
pooled sample -- the same two-level structure as the per-model numbers
elsewhere in this paper, extended with a second resampling axis for model.
"""
import json

import numpy as np

from rendereq_metrics import auroc

DATASETS = ["v4", "v5", "v6"]
MODELS = ["7b", "3b", "internvl"]
FAMILIES = ["bar", "grouped_bar", "line", "log_axis", "pie", "scatter", "stacked_bar"]
N_BOOT = 5000
SEED = 42


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_all():
    """records[model][ds] = list of (instance_id, rea, b1, correct)"""
    records = {m: {} for m in MODELS}
    for m in MODELS:
        for ds in DATASETS:
            rows = []
            for r in load_jsonl(f"results/{ds}_{m}/seed0_scored_full.jsonl"):
                if r.get("rea") is None or r.get("rm_correct") is None or r.get("mean_token_logprob") is None:
                    continue
                # target matches the existing per-family table: is the RM
                # aggregated prediction correct, not the single-render majority
                target = float(r["rm_correct"])
                rows.append((r["instance_id"], r["family"], r["rea"], r["mean_token_logprob"], target))
            records[m][ds] = rows
    return records


def family_pool(records, family, model_sample, instance_idx_by_ds):
    rea_vals, b1_vals, correct_vals = [], [], []
    for m in model_sample:
        for ds in DATASETS:
            rows = [r for r in records[m][ds] if r[1] == family]
            by_iid = {r[0]: r for r in rows}
            iids = sorted(by_iid.keys())
            idxs = instance_idx_by_ds[ds]
            for i in idxs:
                iid = iids[i % len(iids)]
                r = by_iid[iid]
                rea_vals.append(r[2])
                b1_vals.append(r[3])
                correct_vals.append(r[4])
    return np.array(rea_vals), np.array(b1_vals), np.array(correct_vals)


def point_estimate(records, family):
    rea_vals, b1_vals, correct_vals = [], [], []
    for m in MODELS:
        for ds in DATASETS:
            for r in records[m][ds]:
                if r[1] != family:
                    continue
                rea_vals.append(r[2])
                b1_vals.append(r[3])
                correct_vals.append(r[4])
    rea_vals, b1_vals, correct_vals = map(np.array, (rea_vals, b1_vals, correct_vals))
    return auroc(rea_vals, correct_vals), auroc(b1_vals, correct_vals)


def main():
    rng = np.random.default_rng(SEED)
    records = load_all()

    print(f"{'family':>12} {'REA':>7} {'B1':>7} {'leader':>7}   REA CI               B1 CI                 Delta CI")
    for family in FAMILIES:
        rea_point, b1_point = point_estimate(records, family)

        rea_boots, b1_boots, delta_boots = [], [], []
        for _ in range(N_BOOT):
            model_sample = rng.choice(MODELS, size=len(MODELS), replace=True)
            instance_idx_by_ds = {ds: rng.integers(0, 50, size=50) for ds in DATASETS}
            rea_vals, b1_vals, correct_vals = family_pool(records, family, model_sample, instance_idx_by_ds)
            if len(set(correct_vals)) < 2:
                continue
            ra = auroc(rea_vals, correct_vals)
            ba = auroc(b1_vals, correct_vals)
            rea_boots.append(ra)
            b1_boots.append(ba)
            delta_boots.append(ra - ba)

        rea_lo, rea_hi = np.percentile(rea_boots, [2.5, 97.5])
        b1_lo, b1_hi = np.percentile(b1_boots, [2.5, 97.5])
        d_lo, d_hi = np.percentile(delta_boots, [2.5, 97.5])
        leader = "REA" if rea_point > b1_point else "B1"
        sig = "*" if (d_lo > 0 or d_hi < 0) else " "

        print(f"{family:>12} {rea_point:>7.3f} {b1_point:>7.3f} {leader:>7}   "
              f"[{rea_lo:.3f},{rea_hi:.3f}]   [{b1_lo:.3f},{b1_hi:.3f}]   "
              f"[{d_lo:+.3f},{d_hi:+.3f}]{sig}")


if __name__ == "__main__":
    main()
