#!/usr/bin/env python3
"""M9 / X11 (adversarial audit): finite-K behaviour of L-hat. Share of wrong-mode categorical instances
with L-hat = 1, using the first K renderings (K = 4, 6, 8), wrong-mode judged at the same K. Run from the repository root."""
import os, json
from collections import Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NB", "10")
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
out = {}
for m in MODELS:
    out[m] = {}
    for K in [4, 6, 8]:
        Ls = []
        for r in P[m]:
            if r["at"] != "categorical":
                continue
            v = valid(r["ans"][:K], "categorical")
            if len(v) < 2:
                continue
            pred = rm_categorical(v)
            if correct(pred, r["truth"], "categorical"):
                continue
            c = Counter(v); k = len(v)
            Ls.append((1 - c.get(fold(r["truth"]), 0) / k) / (c.most_common(1)[0][1] / k))
        out[m][K] = dict(n=len(Ls), share_L1=float(np.mean(np.isclose(Ls, 1.0))), median=float(np.median(Ls)))
    print(MN[m], {K: f"n={o['n']} L1={o['share_L1']:.2f} med={o['median']:.2f}" for K, o in out[m].items()})
json.dump(out, open(os.path.join(HERE, "audit_lhat_k.json"), "w"), indent=1)
