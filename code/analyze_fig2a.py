#!/usr/bin/env python3
"""
analyze_fig2a.py -- data for Figure 2 panel (a): render-vs-sample advantage.

Two comparisons per model, pooled over the three replicated RENDEQ
instantiations (v4/v5/v6, corrected post-kaleido-fix data):

  RM - SC     : accuracy delta between render marginalization (K=8 renders,
                majority vote) and response self-consistency (K=8 samples at
                a fixed rendering, temperature 0.7, majority vote). Paired
                cluster bootstrap over instances.
  REA - B3    : AUROC delta between render-equivalence agreement and B3
                self-consistency-as-confidence, against the same
                single_acc>0.5 correctness target used throughout the paper.
                Cluster bootstrap over instances (same routine used for the
                REA-vs-B1 comparison in tab:auroc / app:replication).

Usage:
    python3 analyze_fig2a.py
"""
import json

import numpy as np

from rendereq_metrics import (
    rm_categorical, rm_numeric, is_correct,
    cluster_bootstrap_auroc_diff, cluster_bootstrap_mean_diff,
)

DATASETS = ["v4", "v5", "v6"]
MODELS = ["7b", "3b", "internvl"]
UNPARSEABLE = "__UNPARSEABLE__"


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_manifest(ds):
    key = {}
    for r in load_jsonl(f"data/rendeq_{ds}/manifest.jsonl"):
        key[r["instance_id"]] = r["answer"]
    return key


def sc_correct(answers, truth, answer_type):
    """Majority-vote correctness over K=8 self-consistency samples."""
    valid = [a for a in answers if a != UNPARSEABLE and a is not None]
    if not valid:
        return None
    numeric = answer_type == "numeric"
    if numeric:
        try:
            floats = [float(str(a).replace(",", "")) for a in valid]
        except (ValueError, TypeError):
            return None
        pred = rm_numeric(floats)
    else:
        pred = rm_categorical(valid)
    return is_correct(pred, truth["value"], numeric)


def load_model_data(model):
    """Returns dict of instance_id -> {rea, b3, rm_correct, sc_correct, correct, cluster}."""
    rows = []
    for ds in DATASETS:
        manifest = load_manifest(ds)
        scored = {r["instance_id"]: r for r in load_jsonl(f"results/{ds}_{model}/seed0_scored_full.jsonl")}
        baselines = load_jsonl(f"results/{ds}_{model}/baselines_seed0.jsonl")
        for bl in baselines:
            iid = bl["instance_id"]
            sc = scored.get(iid)
            if sc is None or sc.get("rea") is None or sc.get("single_acc") is None:
                continue
            truth = manifest.get(iid)
            if truth is None:
                continue
            b3_answers = bl.get("b3_answers")
            if not b3_answers:
                continue
            sc_acc = sc_correct(b3_answers, truth, sc["answer_type"])
            if sc_acc is None:
                continue
            rows.append({
                "cluster": f"{ds}:{iid}",
                "rea": sc["rea"],
                "b3": bl.get("b3_self_consistency"),
                "rm_correct": float(sc["rm_correct"]),
                "sc_correct": float(sc_acc),
                "correct": float(sc["single_acc"] > 0.5),
            })
    return rows


def main():
    for model in MODELS:
        rows = load_model_data(model)
        clusters = [r["cluster"] for r in rows]
        rea = np.array([r["rea"] for r in rows])
        b3 = np.array([r["b3"] for r in rows])
        correct = np.array([r["correct"] for r in rows])
        rm_c = np.array([r["rm_correct"] for r in rows])
        sc_c = np.array([r["sc_correct"] for r in rows])

        d_auc, lo_auc, hi_auc, p_auc = cluster_bootstrap_auroc_diff(
            clusters, rea, b3, correct, n_boot=5000)
        d_acc, lo_acc, hi_acc, p_acc = cluster_bootstrap_mean_diff(
            clusters, rm_c, sc_c, n_boot=5000)

        print(f"{model}: N={len(rows)}")
        print(f"  REA-B3 AUROC delta : {d_auc:+.3f}  CI=[{lo_auc:+.3f},{hi_auc:+.3f}]  p={p_auc:.4f}")
        print(f"  RM-SC  acc   delta : {d_acc:+.3f}  CI=[{lo_acc:+.3f},{hi_acc:+.3f}]  p={p_acc:.4f}")
        print()


if __name__ == "__main__":
    main()
