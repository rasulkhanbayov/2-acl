#!/usr/bin/env python3
"""Per-token log-probs for EXAONE-4.5-33B's 256-token answers (2026-12-08).

EXAONE's token log-probability (B1) averages over every generated token, and on multi-value arithmetic
questions EXAONE writes out its working first. So its B1 mixes the confidence of the working with the
confidence of the answer. The other models' answer-token B1 variants (audit A2) came from per-token
log-probs; EXAONE's 256-token pools (results/{v}_ex256_merged) were run without them. This script
regenerates every row greedily at the 256-token cap with the same prompt, engine and parser, saves the
per-token log-probs, tokens and special-token flags, and checks each regenerated output against the
stored one. Under greedy decoding the outputs should match; the match rate is printed and stored per row.

Usage (from the repository root):
  python ex_token_logprobs.py --predictions results/v4_ex256_merged/seed0.jsonl \
      --manifest data/rendeq_v4_merged/manifest.jsonl --model LGAI-EXAONE/EXAONE-4.5-33B \
      --out results/a2_v4_ex256_merged/seed0.jsonl
Resumable: rows already done in --out.partial are reused. Writes --out only when every row is done.
--n N regenerates only the first N rows and does not write --out (smoke test).
The manifest's answer field is removed on load and never read.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rendereq_infer import PROMPT_TEMPLATES, build_engine, parse_answer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--n", type=int, default=None, help="regenerate only the first n rows (smoke test)")
    a = ap.parse_args()

    img = {}
    for line in open(a.manifest, encoding="utf-8"):
        r = json.loads(line)
        r.pop("answer", None)                       # never read the key
        for x in r["renderings"]:
            img[(r["instance_id"], x["index"])] = os.path.join(r["image_dir"], x["image"])
    rows = [json.loads(l) for l in open(a.predictions, encoding="utf-8") if l.strip()]
    sel = list(range(len(rows)))[: a.n] if a.n else list(range(len(rows)))

    part = a.out + ".partial"
    done = {}
    if os.path.exists(part):
        for l in open(part, encoding="utf-8"):
            if l.strip():
                d = json.loads(l); done[(d["instance_id"], d["style_idx"])] = d
    todo = [i for i in sel if (rows[i]["instance_id"], rows[i]["style_idx"]) not in done]
    print(f"[e2] {a.predictions}: {len(rows)} rows, {len(sel)} selected, {len(done)} already done, "
          f"{len(todo)} to run, cap {a.max_new_tokens}", flush=True)

    if todo:
        engine = build_engine(a.model, 0.9, backend="hf")
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(part, "a", encoding="utf-8") as fh:
            for n, i in enumerate(todo):
                r = rows[i]
                prompt = PROMPT_TEMPLATES.get(r["qtype"], PROMPT_TEMPLATES["value_read"]).format(question=r["question_text"])
                t0 = time.perf_counter()
                engine.last_token_info = None
                raw, lp = engine.generate_one(prompt, img[(r["instance_id"], r["style_idx"])], 0.0, a.max_new_tokens)
                info = getattr(engine, "last_token_info", None) or {}
                d = dict(r, token_logprobs=info.get("lps"), tokens=info.get("toks"), token_special=info.get("special"),
                         raw_output_regen=raw, parsed_answer_regen=parse_answer(raw, r["answer_type"]),
                         mean_token_logprob_regen=lp, reproduced=(raw == r["raw_output"]),
                         latency_regen_s=time.perf_counter() - t0, max_new_tokens_regen=a.max_new_tokens)
                fh.write(json.dumps(d) + "\n"); fh.flush()
                done[(r["instance_id"], r["style_idx"])] = d
                if n % 50 == 0:
                    rep = sum(done[(rows[j]["instance_id"], rows[j]["style_idx"])]["reproduced"]
                              for j in sel if (rows[j]["instance_id"], rows[j]["style_idx"]) in done)
                    print(f"[e2] {n + 1}/{len(todo)} | {len(info.get('lps') or [])} tokens | reproduced so far "
                          f"{rep}/{len(done)} | parsed {d['parsed_answer_regen']!r}", flush=True)

    ds = [done[(rows[i]["instance_id"], rows[i]["style_idx"])] for i in sel]
    n_rep = sum(d["reproduced"] for d in ds)
    n_parse = sum(d["parsed_answer_regen"] == d["parsed_answer"] for d in ds)
    n_tok = sum(bool(d["token_logprobs"]) for d in ds)
    print(f"[e2] raw output reproduced {n_rep}/{len(ds)} = {n_rep / max(len(ds), 1):.1%} | parsed answer reproduced "
          f"{n_parse}/{len(ds)} = {n_parse / max(len(ds), 1):.1%} | token log-probs present {n_tok}/{len(ds)}", flush=True)
    for d in [d for d in ds if not d["reproduced"]][:5]:
        print("[e2] mismatch:", d["instance_id"], d["style_idx"], repr(d["raw_output"][:60]), repr(d["raw_output_regen"][:60]), flush=True)

    if a.n:
        print("[e2] smoke run: --out not written", flush=True)
        if n_tok < len(ds) or n_parse / max(len(ds), 1) < 0.9:
            sys.exit("[e2] smoke FAILED: token log-probs missing or answers not reproduced")
        return
    with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
        for d in ds:
            fh.write(json.dumps(d) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"[e2] wrote {a.out}: {len(ds)} rows", flush=True)


if __name__ == "__main__":
    main()
