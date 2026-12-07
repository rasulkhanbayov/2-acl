#!/usr/bin/env python3
"""m4 follow-up (2026-12-07): is EXAONE's REA-over-B1 win at 256 tokens an artifact of the longer budget? CPU only.

B1 is the mean log-probability of all generated tokens. Outputs regenerated at 256 tokens include up to 256
tokens of written-out working, which could dilute B1. Checks, all on the ex256 pool with the paper's rules:
  B1_64     B1 with every regenerated output's log-probability taken over its first 64 tokens only (the stored
            64-token value, which the prefix check shows is the same generation)
  B1_64nan  as B1_64, but the 64-token value only for outputs that were cut off at 64 (others unchanged)
  subsets   instances with no regenerated output; instances with one or more; non-arithmetic questions
Run from the repository root:  MODELS="ex256" NB=2000 python3 analysis/analyze_m4_robust.py
Writes analysis/m4_robust.json.
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
import numpy as np

m = MODELS[0]
lp64 = {}
for v in VS:
    for r in map(json.loads, open(f"results/{v}_{m}_merged/seed0.jsonl")):
        if "mean_token_logprob_cap64" in r:
            lp64[(f"{v}:{r['instance_id']}", r["style_idx"])] = (r["mean_token_logprob_cap64"], r["parsed_answer_cap64"] == UNP)
rr = P[m]
for r in rr:
    v, iid = r["pid"].split(":", 1)
    a, b, nreg = [], [], 0
    for k, lp in enumerate(r["lps"]):
        x = lp64.get((r["pid"], k))
        if x is not None:
            nreg += 1
        a.append(x[0] if x is not None else lp)
        b.append(x[0] if (x is not None and x[1]) else lp)
    r["B1_64"] = float(np.mean(a)); r["B1_64cut"] = float(np.mean(b)); r["nreg"] = nreg
O = {"meta": dict(NB=NB, model=m)}
print(f"{MN.get(m, m)}: N={len(rr)}, instances with a regenerated output {sum(r['nreg'] > 0 for r in rr)}")
for k in ("B1", "B1_64", "B1_64cut"):
    d = dA(rr, "rea", k); O[k] = dict(auroc=AU(rr, k), d=d)
    print(f"  REA {AU(rr, 'rea'):.3f} vs {k:9s} {AU(rr, k):.3f}  REA minus it {fmt(d)}")
for name, sub in (("no regenerated output", [r for r in rr if r["nreg"] == 0]),
                  ("one or more regenerated", [r for r in rr if r["nreg"] > 0]),
                  ("non-arithmetic questions", [r for r in rr if r["qt"] != "arithmetic"]),
                  ("arithmetic questions", [r for r in rr if r["qt"] == "arithmetic"])):
    d = dA(sub, "rea", "B1"); d64 = dA(sub, "rea", "B1_64")
    O[name] = dict(n=len(sub), acc=float(np.mean([r["y"] for r in sub])), rea=AU(sub, "rea"), b1=AU(sub, "B1"), d=d, d64=d64)
    print(f"  {name:26s} N={len(sub):4d} RM acc {O[name]['acc']:.3f} | REA {O[name]['rea']:.3f} B1 {O[name]['b1']:.3f} "
          f"REA-B1 {fmt(d)} | REA-B1_64 {fmt(d64)}")
json.dump(O, open(os.environ.get("OUT_JSON", os.path.join(HERE, "m4_robust.json")), "w"), indent=1, default=float)
