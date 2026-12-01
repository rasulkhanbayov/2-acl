#!/usr/bin/env python3
"""Adversarial audit A3 (2026-11-29): P(True) with the question shown, on every rendering.

The original B6 (rendereq_baselines.py) asks "You just answered a question about a
chart with X. Is this answer correct?" without showing the question, and only for rendering 0. Here the
prompt shows the question and the proposed answer, and P(Yes) (renormalized over Yes/No) is computed for
each rendering's own greedy answer on that rendering's image. Analysis uses
  ptrue_q[0]          -> corrected single-rendering P(True)
  mean(ptrue_q[0..7]) -> compute-matched P(True), 8 calls like REA
Never reads the manifest's answer field.

Usage (from render-equivalence/):
  python compute_ptrue_all.py --predictions results/v4_7b_merged/seed0.jsonl \
      --manifest data/rendeq_v4_merged/manifest.jsonl --model Qwen/Qwen2.5-VL-7B-Instruct \
      --out results/a3_v4_7b.jsonl
The merged manifest gives each record's image_dir; --img-dir is the fallback. Resumable.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rendereq_infer import build_engine, UNPARSEABLE  # noqa: E402

P_TRUE_Q_TEMPLATE = (
    "Look at the chart carefully.\n"
    "Question: {question}\n"
    "Proposed answer: {answer}\n"
    "Is the proposed answer correct? Reply with only Yes or No.\n"
    "Answer:"
)
CANDIDATES = ["Yes", "No"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--n", type=int, default=None, help="first n instances only (smoke test)")
    a = ap.parse_args()

    man = {}
    for line in open(a.manifest, encoding="utf-8"):
        r = json.loads(line)
        man[r["instance_id"]] = dict(question=r["question"]["text"], image_dir=r.get("image_dir") or a.img_dir,
                                     images=[x["image"] for x in r["renderings"]])
    preds = defaultdict(dict)
    for line in open(a.predictions, encoding="utf-8"):
        r = json.loads(line)
        preds[r["instance_id"]][r["style_idx"]] = r
    ids = [i for i in man if i in preds]
    if a.n:
        ids = ids[:a.n]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["instance_id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    todo = [i for i in ids if i not in done]
    print(f"[ptrue-all] {len(ids)} instances, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    engine = build_engine(a.model, 0.9, backend="hf")
    with open(a.out, "a", encoding="utf-8") as fh:
        for n, iid in enumerate(todo):
            m = man[iid]; out = []
            for k, img in enumerate(m["images"]):
                p = preds[iid].get(k)
                if p is None:
                    out.append(None); continue
                ans = p.get("parsed_answer")
                if ans in (None, UNPARSEABLE):
                    ans = (p.get("raw_output") or "").strip()[:80]
                prompt = P_TRUE_Q_TEMPLATE.format(question=m["question"], answer=ans)
                probs = engine.generate_first_token_prob(prompt, os.path.join(m["image_dir"], img), CANDIDATES)
                out.append(None if probs is None else probs.get("Yes"))
            fh.write(json.dumps({"instance_id": iid, "ptrue_q": out}) + "\n"); fh.flush()
            if n % 25 == 0:
                print(f"[ptrue-all] {n + 1}/{len(todo)} | r0 {out[0]}", flush=True)
    print(f"[ptrue-all] DONE -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
