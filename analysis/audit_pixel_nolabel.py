#!/usr/bin/env python3
"""Adversarial audit 2026-12-07, Y7: does exact re-rendering beat the mild pixel arm only because some re-renderings
print value labels (bar and log-axis only)? Same comparison as recompute_merged.py section J (target = rendering-0
correctness, shared by both arms), restricted to the five families without value labels, and on bar/log-axis.
CPU only. Run from the repository root with MODELS="7b 3b internvl m4 q32" NB=10."""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ADIR = HERE
src = open(os.path.join(ADIR, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
NBOOT = int(os.environ.get("NBOOT", "2000"))
LABEL_FAMS = {"bar", "log_axis"}
rows = {}
for m in MODELS:
    g = {r["pid"]: r for r in PIX[m]}
    rows[m] = [dict(pid=r["pid"], fam=r["fam"], rea=r["rea"], aug=g[r["pid"]]["rea"], y0=r["y0"], rm=r["y"], rmaug=g[r["pid"]]["y"])
               for r in P[m] if r["pid"] in g]
OUT = {}
for nm, keep in (("no_labels", lambda f: f not in LABEL_FAMS), ("labels", lambda f: f in LABEL_FAMS)):
    OUT[nm] = {}
    for m in MODELS:
        rr = [r for r in rows[m] if keep(r["fam"])]
        da = dA(rr, "rea", "aug", "y0", nb=NBOOT); dm = dM(rr, "rm", "rmaug", nb=NBOOT)
        OUT[nm][m] = dict(n=len(rr), rea=AU(rr, "rea", "y0"), aug=AU(rr, "aug", "y0"), d_auc=da,
                          rm=float(np.mean([r["rm"] for r in rr])), rmaug=float(np.mean([r["rmaug"] for r in rr])), d_acc=dm)
        print(f"{nm:9s} {MN[m]:16s} n={len(rr)} REA {OUT[nm][m]['rea']:.3f} pixel {OUT[nm][m]['aug']:.3f} d {fmt(da)} | "
              f"RM acc {OUT[nm][m]['rm']:.3f} vs {OUT[nm][m]['rmaug']:.3f} d {fmt(dm)}")
json.dump(OUT, open(os.path.join(HERE, "audit_pixel_nolabel.json"), "w"), indent=1, default=float)
