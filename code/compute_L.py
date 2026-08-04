#!/usr/bin/env python3
"""
compute_L.py — empirical diffuseness level L (Proposition prop:lie) per
model and family, pooled over the three replicated instantiations.

Definition (main.tex, Proposition prop:lie): for a wrong-mode instance
(Z=0, i.e. rm_correct is False), errors are "diffuse at level L" if
beta <= (1 - P(a*)) / L, where beta is the modal (wrong) answer's empirical
share and P(a*) is the true answer's empirical share among the K=8
renderings. We invert this per instance to get the empirical L that would
make the bound tight: L_hat = (1 - P(a*)) / beta, and report its
distribution and the implied threshold 1/L_hat, restricted to wrong-mode
instances (L is only defined there -- at Z=1 there is no "wrong mass" to
be diffuse or concentrated).
"""
import json
from collections import Counter, defaultdict

import numpy as np

DATASETS = ["v4", "v5", "v6"]
FAMILIES = ["bar", "grouped_bar", "line", "log_axis", "pie", "scatter", "stacked_bar"]
UNPARSEABLE = "__UNPARSEABLE__"


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def empirical_L(answers, truth):
    """answers: list of parsed answers (categorical, as strings). truth: exact answer."""
    answers = [a for a in answers if a is not None and a != UNPARSEABLE]
    if len(answers) < 2:
        return None
    counts = Counter(answers)
    k = len(answers)
    modal_answer, modal_count = counts.most_common(1)[0]
    beta = modal_count / k
    p_astar = counts.get(str(truth), 0) / k
    if modal_answer == str(truth):
        return None  # Z=1, L undefined (no wrong mass to be diffuse)
    if beta == 0:
        return None
    L_hat = (1 - p_astar) / beta
    return L_hat


def main():
    for model in ["7b", "3b", "internvl"]:
        L_all = []
        by_family = defaultdict(list)
        for ds in DATASETS:
            for r in load_jsonl(f"results/{ds}_{model}/seed0_scored_full.jsonl"):
                if r["answer_type"] != "categorical":
                    continue  # L as defined is for the categorical/modal case
                L = empirical_L(r.get("parsed_answers") or [], r["truth"])
                if L is None:
                    continue
                L_all.append(L)
                by_family[r["family"]].append(L)

        if not L_all:
            continue
        L_arr = np.array(L_all)
        print(f"\n{model}: N(wrong-mode, categorical)={len(L_arr)}")
        print(f"  L distribution: median={np.median(L_arr):.2f}  mean={L_arr.mean():.2f}  "
              f"[p25={np.percentile(L_arr,25):.2f}, p75={np.percentile(L_arr,75):.2f}]")
        print(f"  implied threshold 1/L: median={1/np.median(L_arr):.3f}  mean-of-1/L={np.mean(1/L_arr):.3f}")
        print(f"  fraction with L=1 (no certificate possible): {np.mean(np.isclose(L_arr,1.0,atol=0.01)):.3f}")

        print(f"  {'family':>12} {'n':>4} {'median L':>9} {'1/L':>6}")
        for fam in FAMILIES:
            Ls = by_family.get(fam, [])
            if not Ls:
                continue
            Ls = np.array(Ls)
            print(f"  {fam:>12} {len(Ls):>4} {np.median(Ls):>9.2f} {1/np.median(Ls):>6.3f}")


if __name__ == "__main__":
    main()
