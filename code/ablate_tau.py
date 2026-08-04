#!/usr/bin/env python3
"""
ablate_tau.py — headline numbers (REA-AUROC, RM accuracy, single accuracy) at
tau in {1,2,5,10}% relative tolerance for numeric answers, pooled over the
three replicated instantiations. Categorical instances (about 70% of the
pool) are exact-match and unaffected by tau; only the numeric ~30% moves.
"""
import json

import numpy as np

from rendereq_metrics import (auroc, rea_categorical, rea_numeric,
                               rm_categorical, rm_numeric, is_correct)

DATASETS = ["v4", "v5", "v6"]
UNPARSEABLE = "__UNPARSEABLE__"
TAUS = [0.01, 0.02, 0.05, 0.10]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def rescore_at_tau(model, tau):
    rea_vals, rm_correct_vals, single_vals, target_correct = [], [], [], []
    for ds in DATASETS:
        for r in load_jsonl(f"results/{ds}_{model}/seed0_scored_full.jsonl"):
            if r.get("single_acc") is None:
                continue
            numeric = r["answer_type"] == "numeric"
            answers = [a for a in (r.get("parsed_answers") or []) if a is not None]
            parseable = [a for a in answers if a != UNPARSEABLE]
            if len(parseable) < 1:
                continue

            if numeric:
                try:
                    num_answers = [float(str(a).replace(",", "")) for a in parseable]
                except (ValueError, TypeError):
                    continue
                rea = float(rea_numeric(num_answers, tau=tau)) if len(num_answers) >= 2 else None
                rm_pred = str(rm_numeric(num_answers))
                per_render_correct = [is_correct(a, r["truth"], True, tau=tau) for a in num_answers]
            else:
                rea = float(rea_categorical(parseable)) if len(parseable) >= 2 else None
                rm_pred = rm_categorical(parseable)
                per_render_correct = [is_correct(a, r["truth"], False) for a in parseable]

            if rea is None:
                continue
            rm_correct = float(is_correct(rm_pred, r["truth"], numeric, tau=tau))
            single_acc = float(np.mean(per_render_correct))
            target = float(single_acc > 0.5)

            rea_vals.append(rea)
            rm_correct_vals.append(rm_correct)
            single_vals.append(single_acc)
            target_correct.append(target)
    return (np.array(rea_vals), np.array(rm_correct_vals),
            np.array(single_vals), np.array(target_correct))


def main():
    for model in ["7b", "3b", "internvl"]:
        print(f"\n{model}:")
        print(f"  {'tau':>6} {'REA-AUROC':>10} {'RM-acc':>8} {'single-acc':>11}")
        for tau in TAUS:
            rea, rm, single, target = rescore_at_tau(model, tau)
            auc = auroc(rea, target)
            print(f"  {tau*100:>5.0f}% {auc:>10.3f} {rm.mean():>8.3f} {single.mean():>11.3f}")


if __name__ == "__main__":
    main()
