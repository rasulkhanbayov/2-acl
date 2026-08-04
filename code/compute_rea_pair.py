#!/usr/bin/env python3
"""
compute_rea_pair.py — unbiased pairwise REA (Proposition 1(iii)), pooled over
the three replicated instantiations, alongside the modal REA already reported
in Table tab:e1. Both use the same AUROC target (single_acc > 0.5 at K=8).
"""
import json

import numpy as np

from rendereq_metrics import (auroc, cluster_bootstrap_auroc_diff,
                               rea_pair_categorical, rea_pair_numeric)

DATASETS = ["v4", "v5", "v6"]
UNPARSEABLE = "__UNPARSEABLE__"


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def main():
    for model in ["7b", "3b", "internvl"]:
        rea_modal, rea_pair, correct, clusters = [], [], [], []
        for ds in DATASETS:
            for r in load_jsonl(f"results/{ds}_{model}/seed0_scored_full.jsonl"):
                if r.get("rea") is None or r.get("single_acc") is None:
                    continue
                answers = [a for a in (r.get("parsed_answers") or []) if a is not None and a != UNPARSEABLE]
                if len(answers) < 2:
                    continue
                numeric = r["answer_type"] == "numeric"
                if numeric:
                    try:
                        num_answers = [float(str(a).replace(",", "")) for a in answers]
                        rp = rea_pair_numeric(num_answers)
                    except (ValueError, TypeError):
                        continue
                else:
                    rp = rea_pair_categorical(answers)
                rea_modal.append(r["rea"])
                rea_pair.append(rp)
                correct.append(float(r["single_acc"] > 0.5))
                clusters.append(f"{ds}:{r['instance_id']}")

        rea_modal = np.array(rea_modal)
        rea_pair = np.array(rea_pair)
        correct = np.array(correct)

        auc_modal = auroc(rea_modal, correct)
        auc_pair = auroc(rea_pair, correct)
        d, lo, hi, p = cluster_bootstrap_auroc_diff(clusters, rea_pair, rea_modal, correct, n_boot=5000)

        print(f"{model}: N={len(rea_modal)}")
        print(f"  REA (modal) mean={rea_modal.mean():.3f}  AUROC={auc_modal:.3f}")
        print(f"  REA_pair    mean={rea_pair.mean():.3f}  AUROC={auc_pair:.3f}")
        print(f"  AUROC(pair-modal) = {d:+.4f}  CI=[{lo:+.4f},{hi:+.4f}]  p={p:.4f}")
        print(f"  mean bias (modal-pair) = {(rea_modal-rea_pair).mean():+.3f}")
        print()


if __name__ == "__main__":
    main()
