#!/usr/bin/env python3
"""Red-team check M3 (2026-11-30): exact ties and clustering among concentrated (L-hat = 1) wrong-mode
categorical instances, plus unanimous wrong answers. Writes review_concentrated.json.
Run from the repository root:  MODELS="7b 3b internvl m4 q32" NB=10 python3 analysis/review_concentrated.py"""
import os, json
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
fold = lambda a: str(a).strip().lower()
out = {}; per_inst = defaultdict(list)
for m in MODELS:
    conc = ties = wrong = unan = 0; fam = Counter()
    for r in P[m]:
        if r["at"] != "categorical" or r["y"]:
            continue
        v = [fold(a) for a in r["ans"] if a is not None and a != "__UNPARSEABLE__"]
        c = Counter(v); t = fold(r["truth"]); pred = fold(r["pred"]); wrong += 1
        if len({a for a in v if a != t}) == 1:
            conc += 1; fam[r["fam"]] += 1; per_inst[r["pid"]].append((m, pred))
            ties += c.get(t, 0) == c[pred]
        unan += len(set(v)) == 1
    out[m] = dict(wrong=wrong, conc=conc, ties=ties, unan=unan, share=conc / wrong,
                  share_no_ties=(conc - ties) / (wrong - ties), fam=dict(fam))
    print(m, out[m])
shared = {p: v for p, v in per_inst.items() if max(Counter(x for _, x in v).values()) >= 3}
out["shared"] = sorted(shared); out["n_distinct"] = len(per_inst); out["n_shared_rows"] = sum(len(per_inst[p]) for p in shared)
print("distinct", out["n_distinct"], "shared", len(shared), "rows", out["n_shared_rows"])
json.dump(out, open(os.path.join(HERE, "review_concentrated.json"), "w"), indent=1)
