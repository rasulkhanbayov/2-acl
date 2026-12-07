#!/usr/bin/env python3
"""Red-flag m3 (2026-12-04): token-level aggregation over views, as TTAug in Kaya et al. (ICLR 2026).

For each instance the K views are decoded jointly and every step appends the argmax of the averaged
next-token probabilities (rendereq_infer._HFEngine.generate_token_agg). One answer per instance.
  --manifest data/rendeq_{v}_merged/manifest.jsonl       views = the 8 re-renderings
  --manifest data/rendeq_{v}_aug_merged/manifest.jsonl   views = the 8 pixel augmentations of rendering 0
Each record's own image_dir is used. Same prompt templates and parser as main inference, greedy, 64 new
tokens. The answer key is never loaded (load_model_view strips it). Resumable.

--smoke N runs the identity check instead: for N instances, token aggregation over 8 copies of
rendering 0 must reproduce plain greedy decoding of rendering 0 (averaging identical distributions changes
nothing). Exits with status 3 if more than one of the N differs.

Output rows: instance_id, family, qtype, answer_type, views, raw_output, parsed_answer,
             agg_logprob_mean (mean log of the averaged probability of each chosen token), n_steps, latency_s
"""
import argparse, json, os, sys, time
from rendereq_infer import PROMPT_TEMPLATES, build_engine, load_model_view, parse_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", required=True, choices=["rerender", "pixel"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    a = ap.parse_args()
    recs = load_model_view(a.manifest, n=a.n)
    engine = build_engine(a.model, backend="hf")

    def prompt(r):
        return PROMPT_TEMPLATES.get(r["question"]["qtype"], PROMPT_TEMPLATES["value_read"]).format(question=r["question"]["text"])

    def paths(r):
        return [os.path.join(r["image_dir"], x["image"]) for x in r["renderings"]]

    if a.smoke:
        same = 0
        for r in recs[:a.smoke]:
            p0 = paths(r)[0]
            single, _ = engine.generate_one(prompt(r), p0, 0.0, a.max_new_tokens)
            agg, _ = engine.generate_token_agg(prompt(r), [p0] * len(r["renderings"]), a.max_new_tokens)
            ok = single.strip() == agg.strip(); same += ok
            print(f"[smoke] {r['instance_id']}: single={single.strip()[:60]!r} agg8x={agg.strip()[:60]!r} {'OK' if ok else 'DIFF'}")
        print(f"[smoke] {same}/{a.smoke} identical")
        sys.exit(0 if same >= a.smoke - 1 else 3)

    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["instance_id"] for l in open(a.out)}
    todo = [r for r in recs if r["instance_id"] not in done]
    print(f"[tokagg] {len(recs)} instances, {len(done)} done, {len(todo)} to run ({a.views} views) -> {a.out}")
    n_unp = 0
    with open(a.out, "a", encoding="utf-8") as fh:
        for i, r in enumerate(todo):
            t0 = time.time()
            raw, info = engine.generate_token_agg(prompt(r), paths(r), a.max_new_tokens)
            parsed = parse_answer(raw, r["question"]["answer_type"]); n_unp += parsed == "__UNPARSEABLE__"
            lps = info["chosen_logprob"]
            fh.write(json.dumps(dict(instance_id=r["instance_id"], family=r["family"], qtype=r["question"]["qtype"],
                                     answer_type=r["question"]["answer_type"], views=a.views, n_views=len(r["renderings"]),
                                     raw_output=raw, parsed_answer=parsed,
                                     agg_logprob_mean=(sum(lps) / len(lps)) if lps else None, n_steps=len(lps),
                                     model=a.model, latency_s=round(time.time() - t0, 3))) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(f"[tokagg] {i + 1}/{len(todo)} {r['instance_id']} -> {parsed!r} ({time.time() - t0:.1f}s)", flush=True)
    rows = [json.loads(l) for l in open(a.out)]
    unp = sum(x["parsed_answer"] == "__UNPARSEABLE__" for x in rows)
    print(f"SUMMARY tokagg {a.views}: {len(rows)} rows, parse rate {1 - unp / max(len(rows), 1):.3f}")


if __name__ == "__main__":
    main()
