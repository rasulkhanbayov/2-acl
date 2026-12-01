#!/usr/bin/env python3
"""Red-team check M1 (2026-11-30): detection contrasts on the five families without value labels.
Value labels act only on bar and log-axis charts. Writes review_nolabel.json.
Run from the repository root:  MODELS="7b 3b internvl m4 q32" NB=2000 python3 analysis/review_nolabel.py"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
LABEL_FAMS = {"bar", "log_axis"}
out = {}
for m in MODELS:
    nolab = [r for r in P[m] if r["fam"] not in LABEL_FAMS]; lab = [r for r in P[m] if r["fam"] in LABEL_FAMS]
    out[m] = {"n_nolab": len(nolab), "b3_nolab": dA(nolab, "rea", "B3", nb=NB_SMALL), "b3_lab": dA(lab, "rea", "B3", nb=NB_SMALL),
              "b1_nolab": dA(nolab, "rea", "B1", nb=NB_SMALL), "se_nolab": dA(nolab, "rea", "SE", nb=NB_SMALL)}
    print(m, {k: (fmt(v) if isinstance(v, (list, tuple)) else v) for k, v in out[m].items()})
allr = [dict(r, m=m) for m in MODELS for r in P[m] if r["fam"] not in LABEL_FAMS]
out["mean_b3_nolab"] = d_models(allr, "rea", "B3")[0]; out["mean_b1_nolab"] = d_models(allr, "rea", "B1")[0]
out["mean_b3_nolab_nogemma"] = d_models([r for r in allr if r["m"] != "m4"], "rea", "B3")[0]
json.dump(out, open(os.path.join(HERE, "review_nolabel.json"), "w"), indent=1, default=float)
