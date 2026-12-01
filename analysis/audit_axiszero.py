#!/usr/bin/env python3
"""Final red-team (2026-12-01): a second renderer quirk. On horizontal matplotlib bar, grouped-bar and stacked-bar
charts with axis_zero=True, rendeq_generator sets the CATEGORY axis lower limit to 0, clipping half of the first bar.
Counts affected renderings and compares, within each instance that has both kinds, the accuracy of affected and
unaffected renderings. Writes audit_axiszero.json.
Run from the repository root:  MODELS="7b 3b internvl m4 q32" NB=10 python3 analysis/audit_axiszero.py"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
sys.path.insert(0, os.path.join(HERE, "..", "figures"))
from fig_data import correct
def affected(st, fam):
    return st.get("library") == "matplotlib" and fam in ("bar", "grouped_bar", "stacked_bar") \
        and st.get("bar_orient") == "horizontal" and bool(st.get("axis_zero"))
out = {}
first = P[MODELS[0]]
out["n_affected_renderings"] = int(sum(affected(st, r["fam"]) for r in first for st in r["styles"]))
out["n_renderings"] = int(sum(len(r["styles"]) for r in first))
out["n_instances"] = int(sum(any(affected(st, r["fam"]) for st in r["styles"]) for r in first))
for m in MODELS:
    d = []
    for r in P[m]:
        a = [affected(st, r["fam"]) for st in r["styles"]]
        if not any(a) or all(a):
            continue
        c = [correct(x, r["truth"], r["at"]) for x in r["ans"]]
        d.append(np.mean([c[i] for i in range(len(c)) if a[i]]) - np.mean([c[i] for i in range(len(c)) if not a[i]]))
    d = np.array(d); rng = np.random.default_rng(42)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    out[m] = dict(n=len(d), diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    print(m, out[m])
print({k: v for k, v in out.items() if k.startswith("n_")})
json.dump(out, open(os.path.join(HERE, "audit_axiszero.json"), "w"), indent=1)
