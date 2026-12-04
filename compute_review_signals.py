#!/usr/bin/env python3
"""Review-period experiments M5, m1 and m5 (2026-12-01), one pass per instance, on the merged pools.

  M5  B3 at temperature 1.0: 8 samples on rendering 0, with the prompt, parser and released sampling
      defaults of B3 (rendereq_baselines.py); only the temperature differs from the stored T=0.7 run.
      Semantic entropy is computed from these samples on CPU afterwards.
  m1  P(True) for the RM answer: the prompt shows the question and the aggregated answer (mode, or
      median, of the 8 greedy answers, the paper's RM) and P(Yes) renormalized over Yes/No is read on
      each of the 8 renderings. Index 0 is the single-call version, the mean is compute-matched.
  m5  Standard verbalized confidence (two-stage, answer shown): the model sees the question and a
      proposed answer and states a probability that it is correct. Asked on rendering 0 for rendering
      0's own greedy answer and for the RM answer. Greedy, at most 16 new tokens.

RM is computed from the pool's parsed answers with the paper's rules (unparseable answers dropped,
categorical answers trimmed and case-folded, mode with first-seen tie-break, numeric median, at least
two parseable answers). The answer shown is an original-case answer that RM selected, or the median.
Never reads the manifest's answer field.

Usage (from the repository root):
  python compute_review_signals.py --predictions results/v4_7b_merged/seed0.jsonl \
      --manifest data/rendeq_v4_merged/manifest.jsonl --model Qwen/Qwen2.5-VL-7B-Instruct \
      --out results/rv_v4_7b.jsonl
  --dry-run builds every prompt and RM answer without loading a model and prints a few.
  --n N runs the first N instances only. Resumable: instances already in --out are skipped.
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rendereq_infer import PROMPT_TEMPLATES, UNPARSEABLE, parse_answer  # noqa: E402
from rendereq_metrics import rm_categorical, rm_numeric  # noqa: E402

SC_TEMPERATURE = 1.0
K_SAMPLES = 8
P_TRUE_Q_TEMPLATE = (            # identical to compute_ptrue_all.py, the paper's B6
    "Look at the chart carefully.\n"
    "Question: {question}\n"
    "Proposed answer: {answer}\n"
    "Is the proposed answer correct? Reply with only Yes or No.\n"
    "Answer:"
)
CANDIDATES = ["Yes", "No"]
VCONF_TEMPLATE = (
    "Look at the chart carefully.\n"
    "Question: {question}\n"
    "Proposed answer: {answer}\n"
    "What is the probability that the proposed answer is correct? "
    "Reply with only a number between 0.0 and 1.0, with no other words.\n"
    "Probability:"
)


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return None


def rm_answer(answers, answer_type):
    """(RM key as recompute_merged.py computes it, original-case string to show), or (None, None)."""
    keep = [a for a in answers if a is not None and a != UNPARSEABLE]
    if answer_type == "numeric":
        vals = [(a, num(a)) for a in keep]
        vals = [(a, v) for a, v in vals if v is not None]
        if len(vals) < 2:
            return None, None
        med = float(rm_numeric([v for _, v in vals]))
        for a, v in vals:
            if v == med:
                return med, str(a).strip()
        return med, ("%.6f" % med).rstrip("0").rstrip(".")
    folded = [str(a).strip().lower() for a in keep]
    if len(folded) < 2:
        return None, None
    key = rm_categorical(folded)
    shown = next(str(a).strip() for a in keep if str(a).strip().lower() == key)
    return key, shown


def shown_answer(row):
    a = row.get("parsed_answer")
    if a in (None, UNPARSEABLE):
        a = (row.get("raw_output") or "").strip()[:80]
    return str(a).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    man = {}
    for line in open(a.manifest, encoding="utf-8"):
        r = json.loads(line)
        man[r["instance_id"]] = dict(image_dir=r.get("image_dir") or a.img_dir, images=[x["image"] for x in r["renderings"]])
    rows = defaultdict(dict)
    for line in open(a.predictions, encoding="utf-8"):
        r = json.loads(line)
        rows[r["instance_id"]][r["style_idx"]] = r          # later duplicates replace earlier, as in the analysis
    ids = [i for i in man if i in rows]
    if a.n:
        ids = ids[:a.n]

    jobs = []
    for iid in ids:
        rr = [rows[iid][k] for k in sorted(rows[iid])]
        r0 = rows[iid].get(0)
        q = rr[0]["question_text"]; qt = rr[0]["qtype"]; at = rr[0]["answer_type"]
        key, shown = rm_answer([x.get("parsed_answer") for x in rr], at)
        imgs = [os.path.join(man[iid]["image_dir"], im) for im in man[iid]["images"]]
        jobs.append(dict(iid=iid, q=q, at=at, sc_prompt=PROMPT_TEMPLATES.get(qt, PROMPT_TEMPLATES["value_read"]).format(question=q),
                         r0_shown=None if r0 is None else shown_answer(r0), rm_key=key, rm_shown=shown, imgs=imgs))
    missing = [im for j in jobs for im in j["imgs"] if not os.path.exists(im)]
    print(f"[review] {len(jobs)} instances, {sum(j['rm_key'] is not None for j in jobs)} with an RM answer, "
          f"{len(missing)} missing images", flush=True)
    if missing:
        sys.exit(f"[review] FATAL: missing images, e.g. {missing[:3]}")

    if a.dry_run:
        for j in jobs[:3]:
            print("----", j["iid"], "| RM", repr(j["rm_shown"]), "| r0", repr(j["r0_shown"]))
            print(P_TRUE_Q_TEMPLATE.format(question=j["q"], answer=j["rm_shown"]))
            print(VCONF_TEMPLATE.format(question=j["q"], answer=j["rm_shown"]))
        json.dump({j["iid"]: j["rm_key"] for j in jobs}, open(a.out + ".dryrun_rm.json", "w"))
        print(f"[review] dry run: wrote {a.out}.dryrun_rm.json", flush=True)
        return

    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["instance_id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    todo = [j for j in jobs if j["iid"] not in done]
    print(f"[review] {len(done)} done, {len(todo)} to run | T={SC_TEMPERATURE} K={K_SAMPLES}", flush=True)
    if not todo:
        return
    import numpy as np
    import torch
    from rendereq_infer import build_engine
    from rendereq_baselines import parse_verbalized_conf
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    engine = build_engine(a.model, 0.9, backend="hf")

    def first_prob(prompt, img):
        try:
            p = engine.generate_first_token_prob(prompt, img, CANDIDATES)
            return None if p is None else p.get("Yes")
        except Exception as e:  # noqa: BLE001
            print(f"[review] P(True) error: {e}", file=sys.stderr); return None

    def vconf(question, answer, img):
        if answer is None:
            return None, None
        try:
            raw, _ = engine.generate_one(VCONF_TEMPLATE.format(question=question, answer=answer), img,
                                         temperature=0.0, max_new_tokens=16)
            return parse_verbalized_conf(raw), raw
        except Exception as e:  # noqa: BLE001
            print(f"[review] verbalized error: {e}", file=sys.stderr); return None, None

    with open(a.out, "a", encoding="utf-8") as fh:
        for n, j in enumerate(todo):
            img0 = j["imgs"][0]
            raws, answers = [], []
            for _ in range(K_SAMPLES):
                try:
                    raw, _ = engine.generate_one(j["sc_prompt"], img0, temperature=SC_TEMPERATURE, max_new_tokens=64)
                except Exception as e:  # noqa: BLE001
                    print(f"[review] B3 error on {j['iid']}: {e}", file=sys.stderr); raw = ""
                raws.append(raw); answers.append(parse_answer(raw, j["at"]) if raw else UNPARSEABLE)
            ptrue = ([first_prob(P_TRUE_Q_TEMPLATE.format(question=j["q"], answer=j["rm_shown"]), im) for im in j["imgs"]]
                     if j["rm_shown"] is not None else [None] * len(j["imgs"]))
            vr0, vr0_raw = vconf(j["q"], j["r0_shown"], img0)
            vrm, vrm_raw = vconf(j["q"], j["rm_shown"], img0)
            rec = dict(instance_id=j["iid"], rm_key=j["rm_key"], rm_shown=j["rm_shown"], r0_shown=j["r0_shown"],
                       b3t10_answers=answers, b3t10_raw=raws, ptrue_rm=ptrue,
                       vconf_r0=vr0, vconf_r0_raw=vr0_raw, vconf_rm=vrm, vconf_rm_raw=vrm_raw)
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            if n % 25 == 0:
                print(f"[review] {n + 1}/{len(todo)} | {answers[:3]} | P(True|RM) r0 {ptrue[0]} | vconf r0 {vr0} rm {vrm} "
                      f"raw {vrm_raw!r}", flush=True)

    recs = [json.loads(l) for l in open(a.out, encoding="utf-8")]
    b3p = sum(x != UNPARSEABLE for r in recs for x in r["b3t10_answers"]) / max(1, K_SAMPLES * len(recs))
    pt = sum(r["ptrue_rm"][0] is not None for r in recs if r["rm_shown"] is not None) / max(1, sum(r["rm_shown"] is not None for r in recs))
    v0 = sum(r["vconf_r0"] is not None for r in recs) / max(1, len(recs))
    vm = sum(r["vconf_rm"] is not None for r in recs if r["rm_shown"] is not None) / max(1, sum(r["rm_shown"] is not None for r in recs))
    vary = sum(len({str(x).strip().lower() for x in r["b3t10_answers"] if x != UNPARSEABLE}) > 1 for r in recs) / max(1, len(recs))
    print(f"[review] SUMMARY {a.out}: n={len(recs)} | T=1.0 samples parse {b3p:.3f}, vary on {vary:.3f} of instances | "
          f"P(True|RM) defined {pt:.3f} | verbalized parse r0 {v0:.3f} rm {vm:.3f}", flush=True)
    print(f"[review] DONE -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
