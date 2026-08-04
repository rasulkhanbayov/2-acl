#!/usr/bin/env python3
"""
compute_rfr_rer.py — render-flip rate (RFR) and render-equivalence robustness
(RER) per model and family, pooled over the three replicated instantiations.

RFR = fraction of instances where the K=8 renderings do not all produce the
same answer (rea < 1). Label-free.
RER = mean per-render accuracy across K=8 (== single_acc already in the
scored files). Needs ground truth.
"""
import json
from collections import defaultdict

import numpy as np

DATASETS = ["v4", "v5", "v6"]
FAMILIES = ["bar", "grouped_bar", "line", "log_axis", "pie", "scatter", "stacked_bar"]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def main():
    for model in ["7b", "3b", "internvl"]:
        rfr_all, rer_all = [], []
        by_family = defaultdict(lambda: ([], []))
        for ds in DATASETS:
            for r in load_jsonl(f"results/{ds}_{model}/seed0_scored_full.jsonl"):
                if r.get("rea") is None or r.get("single_acc") is None:
                    continue
                flip = float(r["rea"] < 1.0)
                rer = r["single_acc"]
                rfr_all.append(flip)
                rer_all.append(rer)
                by_family[r["family"]][0].append(flip)
                by_family[r["family"]][1].append(rer)

        print(f"\n{model}: N={len(rfr_all)}  RFR={np.mean(rfr_all):.3f}  RER={np.mean(rer_all):.3f}")
        print(f"  {'family':>12} {'n':>5} {'RFR':>6} {'RER':>6}")
        for fam in FAMILIES:
            flips, rers = by_family.get(fam, ([], []))
            if not flips:
                continue
            print(f"  {fam:>12} {len(flips):>5} {np.mean(flips):>6.3f} {np.mean(rers):>6.3f}")


if __name__ == "__main__":
    main()
