#!/usr/bin/env python3
"""
compute_semantic_entropy.py -- semantic entropy baseline (Kuhn et al. 2023,
Farquhar et al. 2024), added for the rebuttal (ARR review 36pC's ask for
this baseline).

No new inference: reuses B3's existing K=8 temperature-sampled answers at a
fixed rendering (rendereq_baselines.py's b3_answers, already on disk in
results/*/baselines_seed0.jsonl) -- semantic entropy and B3's plain agreement
rate are computed from the exact same K samples, just aggregated differently.

Standard semantic entropy needs a bidirectional-entailment judge to cluster
sampled generations by MEANING, not surface string. For this benchmark's
answer space (a numeric value within tolerance, or an exact categorical
label), entailment reduces to the SAME equivalence relation score_predictions.py
already uses to grade correctness (is_correct's tau-tolerant numeric match /
case-insensitive categorical match) -- two chart-QA answers describe the same
state of the world iff they'd both be graded correct against the same truth,
which is a reasonable, already-validated proxy for "entails and is entailed
by" on this restricted answer space. This avoids introducing a new, untested
NLI/LLM-judge dependency whose own error rate could confound the result.

Entropy is computed over the resulting semantic clusters' empirical
frequencies (natural-log Shannon entropy, following Kuhn et al.), normalized
by log(number of clusters). Sign is flipped so the reported signal (like REA/B1/B6) is
HIGH = confident: semantic_entropy_signal = 1 - normalized_entropy.

NOTE (release): the paper uses cluster_answers() from this file but scores plain negative
entropy (no normalization) against RM correctness, computed in analysis/recompute_merged.py.
The normalized signal and the single_acc > 0.5 target in main() are from an earlier version.

Usage:
    python3 compute_semantic_entropy.py --ds v4 --model 7b
    python3 compute_semantic_entropy.py --all   # runs all 3 models on v4
"""
import argparse
import json
import math
from collections import defaultdict

import numpy as np

from score_predictions import UNPARSEABLE


def equivalent(a: str, b: str, answer_type: str, tau: float = 0.05) -> bool:
    """Same equivalence relation as score_predictions.is_correct, but between
    two model answers rather than a model answer and ground truth -- the
    entailment proxy this script uses in place of a real NLI judge."""
    if a == UNPARSEABLE or b == UNPARSEABLE:
        return False
    if answer_type == "categorical":
        return str(a).strip().lower() == str(b).strip().lower()
    try:
        pa = float(str(a).replace(",", ""))
        pb = float(str(b).replace(",", ""))
        if abs(pb) < 1e-9 and abs(pa) < 1e-9:
            return True
        denom = max(abs(pa), abs(pb), 1e-9)
        return abs(pa - pb) / denom <= tau
    except (ValueError, TypeError):
        return False


def cluster_answers(answers, answer_type):
    """Greedy clustering under the equivalence relation above: each answer
    joins the first existing cluster it's equivalent to a representative of,
    else starts a new cluster. Equivalence here is not guaranteed transitive
    (tau-tolerance chains can drift), so this is an approximation, same
    caveat any greedy semantic-entropy clustering implementation carries."""
    clusters = []  # list of (representative, count)
    for a in answers:
        if a == UNPARSEABLE:
            continue
        placed = False
        for i, (rep, count) in enumerate(clusters):
            if equivalent(a, rep, answer_type):
                clusters[i] = (rep, count + 1)
                placed = True
                break
        if not placed:
            clusters.append((a, 1))
    return clusters


def semantic_entropy_signal(answers, answer_type):
    clusters = cluster_answers(answers, answer_type)
    n = sum(c for _, c in clusters)
    if n == 0:
        return None, 0
    if n == 1 or len(clusters) == 1:
        return 1.0, len(clusters)  # fully concentrated -> max confidence signal
    probs = np.array([c / n for _, c in clusters])
    h = -np.sum(probs * np.log(probs))
    h_norm = h / math.log(len(probs)) if len(probs) > 1 else 0.0
    # guard: log(len(clusters)) can exceed log(n) if some parseable answers
    # were dropped -- clamp to [0,1] defensively
    h_norm = min(max(h_norm, 0.0), 1.0)
    return 1.0 - h_norm, len(clusters)


def run(ds, mkey):
    baselines_path = f"results/{ds}_{mkey}/baselines_seed0.jsonl"
    scored_path = f"results/{ds}_{mkey}/seed0_scored_full.jsonl"
    baselines = [json.loads(l) for l in open(baselines_path, encoding="utf-8")]
    scored = {r["instance_id"]: r for r in
             (json.loads(l) for l in open(scored_path, encoding="utf-8"))}

    out = []
    for b in baselines:
        iid = b["instance_id"]
        srec = scored.get(iid)
        if srec is None:
            continue
        answer_type = b["answer_type"]
        answers = b.get("b3_answers") or []
        sig, n_clusters = semantic_entropy_signal(answers, answer_type)
        out.append({
            "instance_id": iid,
            "family": b["family"],
            "answer_type": answer_type,
            "semantic_entropy_signal": sig,
            "n_clusters": n_clusters,
            "rea": srec.get("rea"),
            "mean_token_logprob": srec.get("mean_token_logprob"),
            "single_acc": srec.get("single_acc"),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="v4")
    ap.add_argument("--model", choices=["3b", "7b", "internvl"])
    ap.add_argument("--all", action="store_true", help="run all 3 models on --ds")
    args = ap.parse_args()

    models = ["3b", "7b", "internvl"] if args.all else [args.model]
    if not args.all and not args.model:
        ap.error("pass --model or --all")

    from rendereq_metrics import auroc

    for mkey in models:
        recs = run(args.ds, mkey)
        out_path = f"results/{args.ds}_{mkey}/semantic_entropy.jsonl"
        with open(out_path, "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")

        valid = [r for r in recs if r["semantic_entropy_signal"] is not None
                and r["rea"] is not None and r["single_acc"] is not None]
        sig = np.array([r["semantic_entropy_signal"] for r in valid])
        rea = np.array([r["rea"] for r in valid])
        b1 = np.array([r["mean_token_logprob"] for r in valid])
        target = np.array([int(r["single_acc"] > 0.5) for r in valid])

        a_sig = auroc(sig, target)
        a_rea = auroc(rea, target)
        a_b1 = auroc(b1, target)
        mean_clusters = np.mean([r["n_clusters"] for r in valid])
        print(f"{args.ds}_{mkey}: N={len(valid)}  "
              f"SemEnt AUROC={a_sig:.3f}  REA AUROC={a_rea:.3f}  B1 AUROC={a_b1:.3f}  "
              f"mean_clusters={mean_clusters:.2f}  -> {out_path}")


if __name__ == "__main__":
    main()
