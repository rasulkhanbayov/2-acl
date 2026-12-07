#!/usr/bin/env python3
"""Regenerate the answers that hit the 64-token cap, with a larger cap (m4 follow-up, 2026-12-06).

EXAONE-4.5-33B writes out its working on multi-value arithmetic questions and runs past the 64 new tokens
every other model fits in. Under greedy decoding, raising the cap changes only outputs that hit it: the first
64 tokens are the same, and an output that stopped earlier stops at the same place. So regenerating just the
long outputs with --max-new-tokens gives exactly what a full run at that cap would give.

Rows are selected by the model's own tokenizer: every row whose stored output is at least --min-tokens long
(default 56, below the 64-token cap to absorb re-tokenization differences), plus every unparseable row.
Each regenerated row is checked:
  prefix  the new output starts with the old one (a stored output that ended in a split multi-byte character
          is compared without its trailing replacement character);
  same    an output that is now shorter than the old cap must equal the old one exactly.
All other rows are copied unchanged. Prompt, engine, parser and B1 (mean log-probability of all generated
tokens) are rendereq_infer.py's own. The manifest's answer field is removed on load and never read.

Usage (from the repository root):
  python retry_truncated.py --predictions results/v4_ex_merged/seed0.jsonl \
      --manifest data/rendeq_v4_merged/manifest.jsonl --model LGAI-EXAONE/EXAONE-4.5-33B \
      --out results/v4_ex256_merged/seed0.jsonl --max-new-tokens 256
Resumable: rows already regenerated in --out.partial are reused. Writes --out only when every row is done.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rendereq_infer import PROMPT_TEMPLATES, UNPARSEABLE, _HF_CACHE_DIR, build_engine, parse_answer  # noqa: E402

OLD_CAP = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--min-tokens", type=int, default=56)
    ap.add_argument("--n", type=int, default=None, help="regenerate only the first n selected rows (smoke test)")
    a = ap.parse_args()

    img = {}
    for line in open(a.manifest, encoding="utf-8"):
        r = json.loads(line)
        r.pop("answer", None)                       # never read the key
        for x in r["renderings"]:
            img[(r["instance_id"], x["index"])] = os.path.join(r["image_dir"], x["image"])
    rows = [json.loads(l) for l in open(a.predictions, encoding="utf-8") if l.strip()]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=_HF_CACHE_DIR)
    ntok = lambda s: len(tok(s or "", add_special_tokens=False)["input_ids"])
    sel = [i for i, r in enumerate(rows) if r["parsed_answer"] == UNPARSEABLE or ntok(r["raw_output"]) >= a.min_tokens]
    if a.n:
        sel = sel[:a.n]
    print(f"[retry] {a.predictions}: {len(rows)} rows, {len(sel)} selected "
          f"({sum(rows[i]['parsed_answer'] == UNPARSEABLE for i in sel)} unparseable), cap {a.max_new_tokens}", flush=True)

    part = a.out + ".partial"
    done = {}
    if os.path.exists(part):
        for l in open(part, encoding="utf-8"):
            if l.strip():
                d = json.loads(l); done[(d["instance_id"], d["style_idx"])] = d
    todo = [i for i in sel if (rows[i]["instance_id"], rows[i]["style_idx"]) not in done]
    print(f"[retry] {len(done)} already regenerated, {len(todo)} to run", flush=True)

    if todo:
        engine = build_engine(a.model, 0.9, backend="hf")
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(part, "a", encoding="utf-8") as fh:
            for n, i in enumerate(todo):
                r = rows[i]
                prompt = PROMPT_TEMPLATES.get(r["qtype"], PROMPT_TEMPLATES["value_read"]).format(question=r["question_text"])
                t0 = time.perf_counter()
                raw, lp = engine.generate_one(prompt, img[(r["instance_id"], r["style_idx"])], 0.0, a.max_new_tokens)
                info = getattr(engine, "last_token_info", None) or {}
                d = dict(r, raw_output=raw, parsed_answer=parse_answer(raw, r["answer_type"]), mean_token_logprob=lp,
                         latency_s=time.perf_counter() - t0, n_new_tokens=len(info.get("lps", [])),
                         max_new_tokens=a.max_new_tokens, raw_output_cap64=r["raw_output"],
                         parsed_answer_cap64=r["parsed_answer"], mean_token_logprob_cap64=r["mean_token_logprob"])
                fh.write(json.dumps(d) + "\n"); fh.flush()
                done[(r["instance_id"], r["style_idx"])] = d
                if n % 25 == 0:
                    print(f"[retry] {n + 1}/{len(todo)} | {d['n_new_tokens']} tokens | parsed {d['parsed_answer']!r}", flush=True)

    # checks over every regenerated row
    n_pre = n_same_short = n_short = n_cap = n_unp_old = n_unp_new = 0
    bad = []
    for i in sel:
        r = rows[i]; d = done[(r["instance_id"], r["style_idx"])]
        old, new = r["raw_output"] or "", d["raw_output"] or ""
        ok = new.startswith(old) or new.startswith(old.rstrip("�"))
        n_pre += ok
        if d["n_new_tokens"] < OLD_CAP:
            n_short += 1; n_same_short += (new == old)
        if d["n_new_tokens"] >= a.max_new_tokens:
            n_cap += 1
        n_unp_old += r["parsed_answer"] == UNPARSEABLE; n_unp_new += d["parsed_answer"] == UNPARSEABLE
        if not ok:
            bad.append((r["instance_id"], r["style_idx"], old[:60], new[:60]))
    print(f"[retry] prefix check: {n_pre}/{len(sel)} regenerated outputs start with the stored 64-token output", flush=True)
    print(f"[retry] same check: {n_same_short}/{n_short} outputs shorter than {OLD_CAP} tokens equal the stored output", flush=True)
    print(f"[retry] unparseable among selected rows: {n_unp_old} before, {n_unp_new} after; "
          f"{n_cap} still hit the {a.max_new_tokens}-token cap", flush=True)
    for b in bad[:10]:
        print("[retry] prefix mismatch:", b, flush=True)

    if a.n:
        print("[retry] smoke run: --out not written", flush=True)
        return
    with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(done.get((r["instance_id"], r["style_idx"]), r)) + "\n")
    os.replace(a.out + ".tmp", a.out)
    tot = len(rows); unp = sum(json.loads(l)["parsed_answer"] == UNPARSEABLE for l in open(a.out, encoding="utf-8"))
    print(f"[retry] wrote {a.out}: {tot} rows, parse-success {tot - unp}/{tot} = {(tot - unp) / tot:.1%} "
          f"({'GATE PASS' if (tot - unp) / tot >= 0.95 else 'GATE FAIL'})", flush=True)


if __name__ == "__main__":
    main()
