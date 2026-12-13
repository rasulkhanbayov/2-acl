#!/usr/bin/env python3
"""A1 follow-up (2026-11-29): impact of the tick-locator bug.

rendeq_generator._apply_grid_ticks always replaces the Y-axis major locator when tick_density != normal.
On a horizontal matplotlib bar chart (bar, log_axis, grouped_bar, stacked_bar) the Y axis carries the
category labels, so the fixed labels are re-mapped onto new tick positions: labels go missing or sit next
to the wrong bar. This script (run from the repository root)
  1. compares per-rendering accuracy on affected and unaffected renderings of the same instances;
  2. recomputes the headline contrasts with every affected rendering treated as missing (K drops to the
     unaffected renderings; B1 averages the unaffected renderings only).
"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NB", "2000")
src = open(os.path.join(HERE, "recompute_merged.py")).read()
# The bug's effect is measured on the pools from before the tick-locator fix, which splice_fixtick.py kept as *_pretick.
for _f in ["seed0.jsonl", "baselines_seed0.jsonl", "seed0_scored_full.jsonl"]:
    src = src.replace(f'/{_f}"', f'/{_f}_pretick"')
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
FAM = {"bar", "log_axis", "grouped_bar", "stacked_bar"}


def bad(fam, st):
    return fam in FAM and st.get("library") == "matplotlib" and st.get("bar_orient") == "horizontal" and st.get("tick_density", "normal") != "normal"


OUTM = {}
for m in MODELS:
    acc_aff, acc_ok = [], []
    pair = []
    clean = []
    for r in P[m]:
        flags = [bad(r["fam"], s) for s in r["styles"]]
        ca = [correct(a, r["truth"], r["at"]) for a, f in zip(r["ans"], flags) if f and a not in (None, UNP)]
        co = [correct(a, r["truth"], r["at"]) for a, f in zip(r["ans"], flags) if not f and a not in (None, UNP)]
        acc_aff += ca; acc_ok += co
        if ca and co:
            pair.append(dict(pid=r["pid"], a=float(np.mean(ca)), o=float(np.mean(co))))
        ans = [UNP if f else a for a, f in zip(r["ans"], flags)]
        rea, pred = agg(ans, r["at"])
        if rea is None:
            continue
        v = valid(ans, r["at"])
        lps = [lp for lp, f in zip(r["lps"], flags) if not f and lp is not None]
        c = dict(r); c.update(rea=rea, pred=pred, y=correct(pred, r["truth"], r["at"]),
                              single=float(np.mean([correct(x, r["truth"], r["at"]) for x in v])), ans=ans,
                              B1=float(np.mean(lps)) if lps else None, any_bad=any(flags))
        clean.append(c)
    o = dict(acc_affected=float(np.mean(acc_aff)), n_affected=len(acc_aff), acc_unaffected=float(np.mean(acc_ok)),
             d_within_instance=dM(pair, "o", "a"), n_clean=len(clean),
             rm_single=dM(clean, "y", "single"), rm_single_all=dM(P[m], "y", "single"),
             rea_b1=dA(clean, "rea", "B1"), rea_b1_all=dA(P[m], "rea", "B1"),
             rea_b3=dA(clean, "rea", "B3"), rea_b6=dA(clean, "rea", "B6"),
             rm=float(np.mean([c["y"] for c in clean])), single=float(np.mean([c["single"] for c in clean])))
    OUTM[m] = o
    for c in clean:
        c["m"] = m
    OUTM.setdefault("_clean", []).extend(clean)
    print(f"{MN[m]:14s} per-rendering accuracy affected {o['acc_affected']:.3f} (n={o['n_affected']}) vs unaffected {o['acc_unaffected']:.3f}; "
          f"within instance unaffected-minus-affected {fmt(o['d_within_instance'])}")
    print(f"{'':14s} affected renderings dropped: single {o['single']:.3f} RM {o['rm']:.3f} RM-single {fmt(o['rm_single'])} (was {fmt(o['rm_single_all'])}) | "
          f"REA-B1 {fmt(o['rea_b1'])} (was {fmt(o['rea_b1_all'])}) | REA-B3 {fmt(o['rea_b3'])} | REA-B6 {fmt(o['rea_b6'])}")
allc = OUTM.pop("_clean")
OUTM["mean_models_rea_b1"] = d_models(allc, "rea", "B1")[0]
print("mean over models REA-B1 with affected renderings dropped:", fmt(OUTM["mean_models_rea_b1"]))
json.dump(OUTM, open(os.path.join(HERE, "audit_mislabel.json"), "w"), indent=1, default=float)
