#!/usr/bin/env python3
"""X1b (adversarial audit): separate the effect of K from signal/label sharing.
For halves A=(0..3) and B=(4..7): REA_A and B1_A are scored (i) in-sample against RM correctness on A,
(ii) out-of-sample against RM correctness on B, (iii) against single-render correctness of B's
renderings (mean, a graded label). Also the K=8 in-sample numbers for reference. Run from the repository root.
EXAONE-4.5-33B:  MODELS="ex256" NB=5000 OUT_JSON=analysis/m4_splithalf.json python3 analysis/audit_splithalf.py"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NB", "1000")
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
H = [(0, 1, 2, 3), (4, 5, 6, 7)]
OUTX = {}
for m in MODELS:
    rows = []
    for r in P[m]:
        for a, b in [(0, 1), (1, 0)]:
            ra, pa = agg([r["ans"][i] for i in H[a]], r["at"]); _, pb = agg([r["ans"][i] for i in H[b]], r["at"])
            lps = [r["lps"][i] for i in H[a]]
            if ra is None or pb is None or any(x is None for x in lps):
                continue
            vb = valid([r["ans"][i] for i in H[b]], r["at"])
            rows.append(dict(pid=r["pid"], m=m, rea=ra, B1=float(np.mean(lps)), yin=correct(pa, r["truth"], r["at"]),
                             yout=correct(pb, r["truth"], r["at"]),
                             yb_major=int(np.mean([correct(x, r["truth"], r["at"]) for x in vb]) > 0.5)))
    o = {}
    for yk in ["yin", "yout", "yb_major"]:
        o[yk] = dict(rea=AU(rows, "rea", yk), b1=AU(rows, "B1", yk), d=dA(rows, "rea", "B1", yk))
    OUTX[m] = o
    print(f"{MN[m]:14s} K=4 in-sample: REA {o['yin']['rea']:.3f} B1 {o['yin']['b1']:.3f} {fmt(o['yin']['d'])} | "
          f"out-of-sample RM: REA {o['yout']['rea']:.3f} B1 {o['yout']['b1']:.3f} {fmt(o['yout']['d'])} | "
          f"other-half majority: {fmt(o['yb_major']['d'])}")
json.dump(OUTX, open(os.environ.get("OUT_JSON", os.path.join(HERE, "audit_splithalf.json")), "w"), indent=1, default=float)
