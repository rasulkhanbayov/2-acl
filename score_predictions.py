#!/usr/bin/env python3
"""
score_predictions.py
====================
Offline scorer for RENDEQ inference runs.

NOTE (release): the summary AUROC table of this script scores against the earlier
majority-of-renderings target (single_acc > 0.5) with rendereq_metrics' case-sensitive categorical
matching. The paper scores against RM correctness with case folding. analysis/recompute_merged.py
recomputes every number in the paper from the raw per-rendering rows under the paper's rules.

THIS IS THE ONLY FILE THAT LOADS THE ANSWER KEY.
The inference harness (rendereq_infer.py) never sees `answer`.

For each instance, groups predictions by instance_id, computes:
  - per-rendering correctness (exact match for categorical, tau=5% for numeric)
  - REA (render-equivalence agreement)
  - RM prediction (mode / median)
  - mean-token-logprob confidence (token-prob baseline)

Writes a per-instance JSONL and prints summary statistics.

Usage:
    python score_predictions.py \\
        --predictions results/probe_qwen7b.jsonl \\
        --manifest    data/rendeq_v4/manifest.jsonl \\
        --out         results/probe_qwen7b_scored.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

# Import label-free metrics from the paper's reference implementation
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rendereq_metrics import rea_categorical, rea_numeric, rm_categorical, rm_numeric, auroc

UNPARSEABLE = "__UNPARSEABLE__"
TAU = 0.05   # relative tolerance for numeric correctness (5%)


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------

def is_correct(parsed: str, truth_value: Any, answer_type: str) -> Optional[bool]:
    """Return True/False, or None if parsed is UNPARSEABLE."""
    if parsed == UNPARSEABLE:
        return None
    if answer_type == "categorical":
        return str(parsed).strip().lower() == str(truth_value).strip().lower()
    else:
        try:
            p = float(str(parsed).replace(",", ""))
            t = float(truth_value)
            if abs(t) < 1e-9:
                return abs(p - t) < 1e-6
            return abs(p - t) / abs(t) <= TAU
        except (ValueError, TypeError):
            return None


# ---------------------------------------------------------------------------
# Load answer key from manifest (offline-only path)
# ---------------------------------------------------------------------------

def load_answer_key(manifest_path: str) -> Dict[str, Dict[str, Any]]:
    """Returns {instance_id: {value, answer_type, reads}}."""
    key = {}
    with open(manifest_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            key[rec["instance_id"]] = rec["answer"]
    return key


# ---------------------------------------------------------------------------
# Group predictions by instance
# ---------------------------------------------------------------------------

def group_by_instance(pred_path: str) -> Dict[str, List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with open(pred_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            groups[rec["instance_id"]].append(rec)
    # sort each group by style_idx
    for iid in groups:
        groups[iid].sort(key=lambda r: r["style_idx"])
    return groups


# ---------------------------------------------------------------------------
# Score one instance
# ---------------------------------------------------------------------------

def score_instance(
    instance_id: str,
    preds: List[Dict[str, Any]],
    answer: Dict[str, Any],
) -> Dict[str, Any]:
    answer_type = answer["answer_type"]
    truth = answer["value"]

    parsed_answers = [p["parsed_answer"] for p in preds]
    correctness = [is_correct(pa, truth, answer_type) for pa in parsed_answers]
    logprobs = [p.get("mean_token_logprob") for p in preds]

    # Filter out UNPARSEABLE for REA/RM (treat as missing, not wrong)
    parseable_mask = [pa != UNPARSEABLE for pa in parsed_answers]
    parseable_answers = [pa for pa, ok in zip(parsed_answers, parseable_mask) if ok]

    # REA
    if len(parseable_answers) < 2:
        rea = None
        rm_pred = parsed_answers[0] if parsed_answers else UNPARSEABLE
    elif answer_type == "categorical":
        rea = float(rea_categorical(parseable_answers))
        rm_pred = rm_categorical(parseable_answers)
    else:
        try:
            numeric_answers = [float(str(a).replace(",", "")) for a in parseable_answers]
            rea = float(rea_numeric(numeric_answers))
            rm_pred = str(rm_numeric(numeric_answers))
        except (ValueError, TypeError):
            rea = None
            rm_pred = UNPARSEABLE

    # RM correctness
    rm_correct = is_correct(str(rm_pred), truth, answer_type) if rm_pred != UNPARSEABLE else None

    # Per-rendering accuracy (ignoring UNPARSEABLE)
    valid_correct = [c for c in correctness if c is not None]
    single_acc = float(np.mean(valid_correct)) if valid_correct else None

    # Token-prob baseline: mean over renderings (higher = more confident)
    valid_lp = [lp for lp in logprobs if lp is not None]
    mean_logprob = float(np.mean(valid_lp)) if valid_lp else None

    n_unparseable = sum(1 for pa in parsed_answers if pa == UNPARSEABLE)

    return {
        "instance_id": instance_id,
        "family": preds[0]["family"],
        "qtype": preds[0]["qtype"],
        "answer_type": answer_type,
        "model": preds[0]["model"],
        "seed": preds[0]["seed"],
        "K": len(preds),
        "n_unparseable": n_unparseable,
        "parsed_answers": parsed_answers,
        "correctness_per_render": correctness,
        "single_acc": single_acc,          # mean accuracy over K renderings
        "rea": rea,                         # label-free reliability signal
        "rm_pred": str(rm_pred),
        "rm_correct": rm_correct,           # RM accuracy (uses ground truth only here)
        "mean_token_logprob": mean_logprob, # token-prob baseline confidence
        "truth": str(truth),
    }


# ---------------------------------------------------------------------------
# E1 comparison table — REA vs all baselines
# ---------------------------------------------------------------------------

def _auroc_safe(scores: List[Optional[float]], correct: List[float]) -> Optional[float]:
    """Compute AUROC, returning None if scores are missing or all-one-class."""
    paired = [(s, c) for s, c in zip(scores, correct) if s is not None]
    if not paired or len(set(c for _, c in paired)) < 2:
        return None
    s_arr = np.array([p[0] for p in paired])
    c_arr = np.array([p[1] for p in paired])
    return float(auroc(s_arr, c_arr))


def e1_comparison_table(
    scored_results: List[Dict[str, Any]],
    baselines: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute the E1 comparison table: AUROC of each confidence signal vs correctness.

    scored_results: list of records from score_instance().
    baselines: dict of {instance_id: baseline_record} from rendereq_baselines.py output.
               If None, only REA and token-logprob are reported.

    Returns a dict with per-signal AUROC and the correctness vector used.
    """
    correct = [float(r["single_acc"] > 0.5) for r in scored_results
               if r["single_acc"] is not None]
    n = len(correct)

    signals = {}

    # REA
    rea_scores = [r["rea"] for r in scored_results if r["single_acc"] is not None]
    signals["REA"] = _auroc_safe(rea_scores, correct)

    # B1: token log-probability (negate: lower logprob = less confident)
    b1_scores = [r["mean_token_logprob"] for r in scored_results if r["single_acc"] is not None]
    # Normalise to [0,1]: exp(logprob) is probability-like; use directly (already negative)
    # Higher (less negative) = more confident, so use as-is (auroc handles direction)
    signals["B1_token_logprob"] = _auroc_safe(b1_scores, correct)

    if baselines is not None:
        def _bl(key):
            # .get(key) not [key]: older baselines files (predating B6) lack
            # b6_p_true entirely, and re-scoring one of those must not crash.
            return [
                baselines[r["instance_id"]].get(key)
                if r["instance_id"] in baselines else None
                for r in scored_results if r["single_acc"] is not None
            ]
        signals["B2_verbalized_conf"] = _auroc_safe(_bl("b2_verbalized_conf"), correct)
        signals["B3_self_consistency"] = _auroc_safe(_bl("b3_self_consistency"), correct)
        signals["B4_khan_fu"]          = _auroc_safe(_bl("b4_khan_fu"), correct)
        signals["B5_prompt_ensemble"]  = _auroc_safe(_bl("b5_prompt_ensemble"), correct)
        signals["B6_p_true"]           = _auroc_safe(_bl("b6_p_true"), correct)

    best_baseline = max(
        (v for k, v in signals.items() if k != "REA" and v is not None),
        default=None
    )

    return {
        "n_instances": n,
        "signals": signals,
        "best_baseline_auroc": best_baseline,
        "rea_auroc": signals.get("REA"),
        "rea_wins": (signals.get("REA") is not None and best_baseline is not None
                     and signals["REA"] >= best_baseline),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(pred_path: str, manifest_path: str, out_path: str,
         baselines_path: Optional[str] = None):
    print(f"[score] loading answer key from {manifest_path}")
    answer_key = load_answer_key(manifest_path)

    print(f"[score] loading predictions from {pred_path}")
    groups = group_by_instance(pred_path)

    # Load baselines if provided
    baselines: Optional[Dict[str, Dict]] = None
    if baselines_path and os.path.exists(baselines_path):
        baselines = {}
        with open(baselines_path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                baselines[rec["instance_id"]] = rec
        print(f"[score] loaded baselines for {len(baselines)} instances from {baselines_path}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    results = []
    n_missing_key = 0
    with open(out_path, "w", encoding="utf-8") as out_fh:
        for iid, preds in groups.items():
            if iid not in answer_key:
                n_missing_key += 1
                continue
            scored = score_instance(iid, preds, answer_key[iid])
            # Merge baseline signals into scored record if available
            if baselines and iid in baselines:
                bl = baselines[iid]
                scored["b2_verbalized_conf"] = bl.get("b2_verbalized_conf")
                scored["b3_self_consistency"] = bl.get("b3_self_consistency")
                scored["b4_khan_fu"] = bl.get("b4_khan_fu")
                scored["b5_prompt_ensemble"] = bl.get("b5_prompt_ensemble")
                scored["b6_p_true"] = bl.get("b6_p_true")
            results.append(scored)
            out_fh.write(json.dumps(scored) + "\n")

    if not results:
        print("[score] No results to report.")
        return

    # Summary statistics
    single_accs = [r["single_acc"] for r in results if r["single_acc"] is not None]
    rm_corrects = [r["rm_correct"] for r in results if r["rm_correct"] is not None]
    reas = [r["rea"] for r in results if r["rea"] is not None]
    n_unparse = sum(r["n_unparseable"] for r in results)
    total_preds = sum(r["K"] for r in results)
    parse_rate = 1.0 - n_unparse / total_preds if total_preds > 0 else 0

    # E1 comparison table
    e1 = e1_comparison_table(results, baselines)

    model_name = results[0]["model"] if results else "unknown"
    print(f"\n[score] === SUMMARY ({len(results)} instances, model={model_name}) ===")
    print(f"  parse-success      : {parse_rate:.1%}  ({n_unparse} unparseable / {total_preds})")
    print(f"  single-render acc  : {np.mean(single_accs):.3f}" if single_accs else "  single-render acc  : N/A")
    print(f"  RM acc             : {np.mean([float(c) for c in rm_corrects]):.3f}" if rm_corrects else "  RM acc             : N/A")
    print(f"  mean REA           : {np.mean(reas):.3f}" if reas else "  mean REA           : N/A")

    print(f"\n[score] === E1 COMPARISON TABLE (AUROC, N={e1['n_instances']}) ===")
    for signal, auc in sorted(e1["signals"].items(),
                               key=lambda x: (x[1] or 0), reverse=True):
        marker = " <-- REA" if signal == "REA" else ""
        val = f"{auc:.3f}" if auc is not None else " N/A"
        print(f"  {signal:25s}: {val}{marker}")

    if e1["rea_wins"] is True:
        print(f"\n  [E1 directional PASS] REA ({e1['rea_auroc']:.3f}) >= "
              f"best baseline ({e1['best_baseline_auroc']:.3f})")
    elif e1["best_baseline_auroc"] is not None and e1["rea_auroc"] is not None:
        print(f"\n  [E1 directional FAIL] REA ({e1['rea_auroc']:.3f}) < "
              f"best baseline ({e1['best_baseline_auroc']:.3f}) — investigate before full run")
    else:
        print(f"\n  [E1] Baselines not yet available — run rendereq_baselines.py first")

    if n_missing_key:
        print(f"\n  WARNING: {n_missing_key} predictions had no answer key entry")
    print(f"  Results written to : {out_path}")

    if parse_rate < 0.95:
        print("\n  [GATE FAIL] parse-success < 95%")
    else:
        print("\n  [GATE PASS] parse-success >= 95%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Offline scorer for RENDEQ predictions")
    ap.add_argument("--predictions", required=True, help="Output JSONL from rendereq_infer.py")
    ap.add_argument("--manifest", required=True, help="manifest.jsonl with answer keys")
    ap.add_argument("--out", required=True, help="Scored output JSONL path")
    ap.add_argument("--baselines", default=None,
                    help="Baselines JSONL from rendereq_baselines.py (optional; enables E1 table)")
    args = ap.parse_args()
    main(args.predictions, args.manifest, args.out, baselines_path=args.baselines)
