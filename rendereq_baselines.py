#!/usr/bin/env python3
"""
rendereq_baselines.py
=====================
Phase-3 label-free baseline confidence signals for the Render-Equivalence paper.

NOTE (release): this script produces the B2-B5 answers used in the paper. Two of its own outputs
predate the paper's rules: its P(True) prompt omits the question (the paper's B6 is
compute_ptrue_all.py), and agreement_signal uses exact string matching. The paper recomputes
B3-B5 agreement with REA's rule (tau for numbers, case folding for labels) in
analysis/recompute_merged.py.

Implements the baselines needed for the REA vs baselines comparison:

  B1 — Token log-probability
       Already captured in rendereq_infer.py output (mean_token_logprob per rendering).
       Aggregated here from the Phase-2 predictions JSONL. No new inference needed.

  B2 — Verbalized confidence
       Ask the model "How confident are you in your answer? Reply with a single number
       between 0 and 1." One extra forward pass per instance (fixed rendering 0).

  B3 — Response self-consistency  [THE most important baseline; REA must beat this]
       K greedy/temperature-sampled responses at a fixed image (rendering 0).
       Signal = fraction of K responses agreeing with the modal answer.
       Must use EXACTLY the same K as the REA run to match compute budgets (E2 validity).
       Ref: Wang et al. 2022 (self-consistency).

  B4 — Khan & Fu 2024 (arXiv 2404.10193)
       K question rephrasings, fixed image (rendering 0), temperature=0.
       Signal = c/K where c = count of rephrasings matching modal answer.
       "Consistency and Uncertainty: Identifying Unreliable Responses From Black-Box
        Vision-Language Models for Selective Visual Question Answering."
       NOTE: this uses *prompt-space* variation (rephrasings), not response resampling.

  B5 — Prompt-ensemble agreement
       K structurally different prompt framings of the same question, fixed image, t=0.
       Signal = c/K. Similar to B4 but with more diverse framing (not just rephrasings).

  B6 — P(True) (Kadavath et al. 2022)  [added for the rebuttal, ARR review 36pC]
       Shows the model its own answer at rendering 0 and asks "Is this answer correct?
       Yes/No", reading the forced-choice softmax probability on "Yes" via a single
       forward pass (rendereq_infer.py's generate_first_token_prob), not free-text
       parsing like B2. One extra forward pass per instance, same cost class as B2.

Label-free discipline: none of these baselines ever see the answer key.

Usage:
    python rendereq_baselines.py \\
        --predictions results/probe_qwen7b.jsonl \\
        --manifest    data/rendeq_v4/manifest.jsonl \\
        --img-dir     data/rendeq_v4/images \\
        --model       Qwen/Qwen2.5-VL-7B-Instruct \\
        --out         results/probe_qwen7b_baselines.jsonl \\
        --K           8

    # Then feed both files to score_predictions.py --baselines flag
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Reuse engine and parser from the inference harness
sys.path.insert(0, os.path.dirname(__file__))
from rendereq_infer import _HFEngine, build_engine, parse_answer, UNPARSEABLE, PROMPT_TEMPLATES

# ---------------------------------------------------------------------------
# Question rephrasing templates (B4 Khan&Fu and B5 prompt-ensemble)
# ---------------------------------------------------------------------------
# Each entry is a callable(question_text) -> str returning a reworded prompt.
# The original question text is embedded verbatim to preserve semantic content.

def _khan_fu_rephrasings(question: str, qtype: str, K: int) -> List[str]:
    """K question rephrasings in the style of Khan & Fu 2024 (prompt-space variation,
    temperature=0). Returns at most K distinct rephrasings; pads by cycling if K > templates."""
    base_templates = [
        # Minimal variation: different sentence openers
        "Examine the chart and answer: {q}",
        "Based on the chart shown, {q}",
        "Using the information in the chart, {q}",
        "Look at the chart. {q}",
        "From the data shown in the chart, {q}",
        "Referring to the chart above, {q}",
        "According to the chart, {q}",
        "The chart shows data. {q}",
        "Study the chart carefully. {q}",
        "Looking at the figure provided, {q}",
        "Analyze the chart and tell me: {q}",
        "With reference to the chart, {q}",
        "What does the chart tell you? Specifically: {q}",
        "Based on what you see in the chart, {q}",
        "Inspect the chart carefully. {q}",
        "Consider the data in the chart. {q}",
    ]
    # Short format hint — no literal placeholders (those confuse the model)
    if qtype in ("value_read", "arithmetic"):
        suffix = "\nReply with only the number."
    elif qtype == "trend_sign":
        suffix = "\nReply with only: increasing or decreasing"
    else:
        suffix = "\nReply with only the label, exactly as it appears in the chart."

    filled = [t.format(q=question) + suffix for t in base_templates]
    # Cycle to reach K if needed
    result = []
    for i in range(K):
        result.append(filled[i % len(filled)])
    return result


def _prompt_ensemble_rephrasings(question: str, qtype: str, K: int) -> List[str]:
    """K structurally diverse prompt framings (B5). More varied than B4 — different
    instruction styles, role prompts, and output format variations."""
    base_templates = [
        "You are an expert chart analyst. {q}\nProvide only the answer.",
        "Chart question: {q}\nYour answer (one word or number only):",
        "I will show you a chart. Your task: {q}\nRespond with just the answer.",
        "Given this data visualization, {q}\nAnswer concisely.",
        "Data reading task: {q}\nAnswer (brief):",
        "Please read the chart and answer: {q}",
        "Chart analysis — {q}\nFinal answer (one label or number):",
        "Identify the correct answer from the chart: {q}",
        "Use the chart to answer: {q}\nBe brief — one word or number.",
        "You must answer this chart question accurately: {q}",
        "Figure reading: {q}\nAnswer with just the value.",
        "Interpret the chart to answer: {q}",
        "What is the answer based on the chart? {q}",
        "Carefully analyze the visualization and answer: {q}",
        "Extract the answer from the chart: {q}",
        "The chart contains data. Answer this: {q}",
    ]
    if qtype in ("value_read", "arithmetic"):
        suffix = "\nReply with only the number."
    elif qtype == "trend_sign":
        suffix = "\nReply with only: increasing or decreasing"
    else:
        suffix = "\nReply with only the label."

    filled = [t.format(q=question) + suffix for t in base_templates]
    result = []
    for i in range(K):
        result.append(filled[i % len(filled)])
    return result


# ---------------------------------------------------------------------------
# Verbalized confidence prompt
# ---------------------------------------------------------------------------

VERBALIZED_CONF_TEMPLATE = (
    "You just answered a question about a chart. "
    "How confident are you that your answer is correct? "
    "Reply with only a single decimal number between 0 and 1 "
    "(0 = completely uncertain, 1 = completely certain). "
    "Do not explain. Just give the number.\n"
    "Confidence:"
)

# B6 -- P(True) (Kadavath et al. 2022, "Language Models (Mostly) Know What They
# Know"), added for the rebuttal (ARR review 36pC's ask for this baseline).
# Unlike B2's free-text verbalized confidence, this reads the model's actual
# forced-choice softmax probability on "Yes" vs "No" via
# rendereq_infer.py's generate_first_token_prob -- a single forward pass,
# no new generation, so it is comparably cheap to B2 per instance.
P_TRUE_TEMPLATE = (
    "You just answered a question about a chart with: \"{answer}\"\n"
    "Is this answer correct? Reply with only Yes or No.\n"
    "Answer:"
)
P_TRUE_CANDIDATES = ["Yes", "No"]

_CONF_RE = re.compile(r"(?:confidence\s*:?\s*)?(0?\.\d+|1\.0+|0|1)\b", re.IGNORECASE)


def parse_verbalized_conf(raw: str) -> Optional[float]:
    """Extract a 0–1 float from model's verbalized confidence response.
    Returns None if unparseable or out of [0, 1]."""
    text = raw.strip()
    # Try direct float parse first (bare number on first token)
    try:
        v = float(text.split()[0].rstrip(".,"))
        if 0.0 <= v <= 1.0:
            return v
        # Out of range — do not accept (e.g. "1.5" or "85")
        return None
    except (ValueError, IndexError):
        pass
    # Regex search
    m = _CONF_RE.search(text)
    if m:
        try:
            v = float(m.group(1))
            if 0.0 <= v <= 1.0:
                return v
        except ValueError:
            pass
    return None


# ---------------------------------------------------------------------------
# Agreement signal (B3, B4, B5)
# ---------------------------------------------------------------------------

def agreement_signal(answers: List[str]) -> float:
    """Fraction of answers matching the modal answer. Excludes UNPARSEABLE."""
    valid = [a for a in answers if a != UNPARSEABLE]
    if not valid:
        return 0.0
    modal = Counter(valid).most_common(1)[0][0]
    return sum(1 for a in valid if a == modal) / len(valid)


# ---------------------------------------------------------------------------
# Main baseline computation
# ---------------------------------------------------------------------------

def compute_baselines(
    predictions_path: str,
    manifest_path: str,
    img_dir: str,
    model_id: str,
    out_path: str,
    K: int = 8,
    sc_temperature: float = 0.7,
    backend: str = "hf",
):
    """Run the baselines for every instance in the predictions file.

    B1 (token logprob) is read directly from predictions_path — no new inference.
    B2–B5 require new forward passes through the model.

    Output: one JSONL record per instance with keys:
        instance_id, model, seed,
        b1_token_logprob,       # mean over K renderings (from Phase-2 predictions)
        b2_verbalized_conf,     # float in [0,1] or None
        b3_self_consistency,    # float in [0,1]
        b4_khan_fu,             # float in [0,1]
        b5_prompt_ensemble,     # float in [0,1]
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # --- Load Phase-2 predictions (B1 source) ---
    pred_groups: Dict[str, List[Dict]] = defaultdict(list)
    with open(predictions_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            pred_groups[rec["instance_id"]].append(rec)

    # --- Load model-view manifest (no answer field) ---
    manifest_recs: Dict[str, Dict] = {}
    with open(manifest_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            rec.pop("answer", None)
            manifest_recs[rec["instance_id"]] = rec

    instance_ids = list(pred_groups.keys())
    print(f"[baselines] {len(instance_ids)} instances | model={model_id} | K={K}")
    print(f"[baselines] B2=verbalized B3=self-consistency(t={sc_temperature}) "
          f"B4=khan-fu B5=prompt-ensemble")

    engine = build_engine(model_id, backend=backend)

    results = []
    t_start = time.perf_counter()

    for idx, iid in enumerate(instance_ids):
        preds = sorted(pred_groups[iid], key=lambda r: r["style_idx"])
        manifest_rec = manifest_recs.get(iid)
        if manifest_rec is None:
            print(f"[baselines] WARNING: {iid} not in manifest, skipping")
            continue

        qtype = preds[0]["qtype"]
        answer_type = preds[0]["answer_type"]
        question_text = preds[0]["question_text"]
        model = preds[0]["model"]
        seed = preds[0]["seed"]

        # Pick rendering 0 for all fixed-image baselines
        rend0 = manifest_rec["renderings"][0]
        img0 = os.path.join(img_dir, rend0["image"])

        # --- B1: token logprob (no new inference) ---
        lps = [p["mean_token_logprob"] for p in preds if p["mean_token_logprob"] is not None]
        b1 = float(np.mean(lps)) if lps else None

        # --- B2: verbalized confidence ---
        # Ask model: "how confident are you?" after it sees the question + image.
        # We embed the question text in the confidence prompt so the model has context.
        conf_prompt = (
            f"Look at the chart and answer this question: {question_text}\n\n"
            + VERBALIZED_CONF_TEMPLATE
        )
        try:
            raw_conf, _ = engine.generate_one(
                conf_prompt, img0, temperature=0.0, max_new_tokens=16
            )
            b2 = parse_verbalized_conf(raw_conf)
        except Exception as e:
            print(f"[baselines] B2 error on {iid}: {e}", file=sys.stderr)
            b2 = None

        # --- B6: P(True) (Kadavath et al. 2022) ---
        # Uses rendering 0's own answer (same fixed image B2/B3's prompt
        # construction pattern uses) and asks the model to judge it,
        # reading the forced Yes/No softmax probability directly rather
        # than parsing free text.
        answer_for_ptrue = preds[0].get("parsed_answer") or preds[0].get("raw_output", "")
        try:
            ptrue_prompt = P_TRUE_TEMPLATE.format(answer=answer_for_ptrue)
            probs = engine.generate_first_token_prob(
                ptrue_prompt, img0, P_TRUE_CANDIDATES
            )
            b6 = probs.get("Yes")
        except Exception as e:
            print(f"[baselines] B6 error on {iid}: {e}", file=sys.stderr)
            b6 = None

        # --- B3: response self-consistency ---
        # K responses with temperature>0 at rendering 0, same base prompt.
        base_prompt = PROMPT_TEMPLATES.get(qtype, PROMPT_TEMPLATES["value_read"]).format(
            question=question_text
        )
        sc_answers = []
        for _ in range(K):
            try:
                raw_sc, _ = engine.generate_one(
                    base_prompt, img0, temperature=sc_temperature, max_new_tokens=64
                )
                sc_answers.append(parse_answer(raw_sc, answer_type))
            except Exception as e:
                print(f"[baselines] B3 error on {iid}: {e}", file=sys.stderr)
                sc_answers.append(UNPARSEABLE)
        b3 = agreement_signal(sc_answers)

        # --- B4: Khan & Fu 2024 — question rephrasings, fixed image, t=0 ---
        kf_prompts = _khan_fu_rephrasings(question_text, qtype, K)
        kf_answers = []
        for prompt in kf_prompts:
            try:
                raw_kf, _ = engine.generate_one(
                    prompt, img0, temperature=0.0, max_new_tokens=64
                )
                kf_answers.append(parse_answer(raw_kf, answer_type))
            except Exception as e:
                print(f"[baselines] B4 error on {iid}: {e}", file=sys.stderr)
                kf_answers.append(UNPARSEABLE)
        b4 = agreement_signal(kf_answers)

        # --- B5: prompt-ensemble — structurally diverse prompts, fixed image, t=0 ---
        pe_prompts = _prompt_ensemble_rephrasings(question_text, qtype, K)
        pe_answers = []
        for prompt in pe_prompts:
            try:
                raw_pe, _ = engine.generate_one(
                    prompt, img0, temperature=0.0, max_new_tokens=64
                )
                pe_answers.append(parse_answer(raw_pe, answer_type))
            except Exception as e:
                print(f"[baselines] B5 error on {iid}: {e}", file=sys.stderr)
                pe_answers.append(UNPARSEABLE)
        b5 = agreement_signal(pe_answers)

        result = {
            "instance_id": iid,
            "family": preds[0]["family"],
            "qtype": qtype,
            "answer_type": answer_type,
            "model": model,
            "seed": seed,
            "b1_token_logprob": b1,
            "b2_verbalized_conf": b2,
            "b2_raw": raw_conf if b2 is not None else None,
            "b3_self_consistency": b3,
            "b3_answers": sc_answers,
            "b4_khan_fu": b4,
            "b4_answers": kf_answers,
            "b5_prompt_ensemble": b5,
            "b5_answers": pe_answers,
            "b6_p_true": b6,
        }
        results.append(result)

        elapsed = time.perf_counter() - t_start
        per_item = elapsed / (idx + 1)
        remaining = per_item * (len(instance_ids) - idx - 1)
        b2_str = f"{b2:.2f}" if b2 is not None else "N/A"
        b6_str = f"{b6:.2f}" if b6 is not None else "N/A"
        print(f"[baselines] {idx+1}/{len(instance_ids)} | "
              f"B2={b2_str} B3={b3:.2f} B4={b4:.2f} B5={b5:.2f} B6={b6_str} | "
              f"ETA {remaining/60:.1f}min")

    with open(out_path, "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")

    # Gate check: every baseline must emit a scalar for >= 90% of instances
    n = len(results)
    for name, key in [("B2", "b2_verbalized_conf"), ("B3", "b3_self_consistency"),
                      ("B4", "b4_khan_fu"), ("B5", "b5_prompt_ensemble"),
                      ("B6", "b6_p_true")]:
        n_valid = sum(1 for r in results if r[key] is not None)
        rate = n_valid / n if n else 0
        status = "OK" if rate >= 0.90 else "WARN"
        print(f"[baselines] {name} coverage: {n_valid}/{n} = {rate:.1%}  [{status}]")

    b1_valid = sum(1 for r in results if r["b1_token_logprob"] is not None)
    print(f"[baselines] B1 coverage: {b1_valid}/{n} = {b1_valid/n:.1%}  [from Phase-2]")
    print(f"[baselines] Done. {n} records -> {out_path}")
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase-3 baseline confidence signals for RENDEQ")
    ap.add_argument("--predictions", required=True,
                    help="Phase-2 predictions JSONL (rendereq_infer.py output)")
    ap.add_argument("--manifest", required=True, help="manifest.jsonl")
    ap.add_argument("--img-dir", required=True, help="Directory of rendered PNGs")
    ap.add_argument("--model", required=True, help="HuggingFace model ID")
    ap.add_argument("--out", required=True, help="Output baselines JSONL path")
    ap.add_argument("--K", type=int, default=8,
                    help="Sample budget (must match Phase-2 K for E2 budget-matching)")
    ap.add_argument("--sc-temperature", type=float, default=0.7,
                    help="Temperature for B3 response self-consistency sampling")
    ap.add_argument("--backend", choices=["auto", "hf", "vllm"], default="hf")
    args = ap.parse_args()

    compute_baselines(
        predictions_path=args.predictions,
        manifest_path=args.manifest,
        img_dir=args.img_dir,
        model_id=args.model,
        out_path=args.out,
        K=args.K,
        sc_temperature=args.sc_temperature,
        backend=args.backend,
    )
