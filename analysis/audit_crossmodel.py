#!/usr/bin/env python3
"""Adversarial audit 2026-12-07, Y8 (ledger X3): cross-model agreement as a second signal, on existing outputs.
XM(m, i) = share of the other models whose aggregated (RM) answer matches model m's RM answer on instance i
(categorical: folded string equality, numeric: within tau of m's answer, the grading rule with m's answer as key).
Variant XMf uses only models from other families (Qwen2.5-VL / InternVL2 / Gemma-3).
Scored against RM correctness: all instances, and on categorical concentrated (L-hat=1) and diffuse wrong modes
(positives = all correct categorical instances). Compared with REA and B1. CPU only.
Run from the repository root with MODELS="7b 3b internvl m4 q32" NB=10."""
import os, json
from collections import Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ADIR = HERE
src = open(os.path.join(ADIR, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
NBOOT = int(os.environ.get("NBOOT", "2000"))
FAM = {"7b": "qwen", "3b": "qwen", "q32": "qwen", "internvl": "ivl", "m4": "gemma"}
BY = {m: {r["pid"]: r for r in P[m]} for m in MODELS}


def same(a, b, at):
    if a is None or b is None:
        return 0
    return int(correct(a, b, at))


def lh(r):
    v = valid(r["ans"], "categorical"); c = Counter(v); k = len(v)
    return (1 - c.get(fold(r["truth"]), 0) / k) / (c.most_common(1)[0][1] / k)


def au(s, y):
    s = np.asarray(s, float); y = np.asarray(y, int); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    rk = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


D = {}
for m in MODELS:
    others = [o for o in MODELS if o != m]; ofam = [o for o in others if FAM[o] != FAM[m]]
    rows = []
    for r in P[m]:
        if r["B1"] is None:
            continue
        xs = [same(BY[o][r["pid"]]["pred"], r["pred"], r["at"]) for o in others if r["pid"] in BY[o]]
        xf = [same(BY[o][r["pid"]]["pred"], r["pred"], r["at"]) for o in ofam if r["pid"] in BY[o]]
        d = dict(pid=r["pid"], at=r["at"], qt=r["qt"], y=r["y"], rea=r["rea"], B1=r["B1"], XM=float(np.mean(xs)), XMf=float(np.mean(xf)))
        d["grp"] = "pos" if r["y"] == 1 else ("num" if r["at"] != "categorical" else ("conc" if np.isclose(lh(r), 1.0) else "diff"))
        rows.append(d)
    D[m] = rows


def auc_on(sig, g):
    def f(rows):
        if g == "all":
            return au([r[sig] for r in rows], [r["y"] for r in rows])
        rr = [r for r in rows if r["at"] == "categorical"]
        pos = [r[sig] for r in rr if r["grp"] == "pos"]; neg = [r[sig] for r in rr if r["grp"] == g]
        return au(pos + neg, [1] * len(pos) + [0] * len(neg)) if neg else np.nan
    return f


def boot(statfn, seed=0):
    rg = np.random.default_rng(seed)
    pids = sorted({r["pid"] for m in MODELS for r in D[m]})
    by = {m: {} for m in MODELS}
    for m in MODELS:
        for r in D[m]:
            by[m].setdefault(r["pid"], []).append(r)
    pts = {m: statfn(D[m]) for m in MODELS}; bs = {m: [] for m in MODELS}
    for _ in range(NBOOT):
        dr = rg.integers(0, len(pids), len(pids))
        for m in MODELS:
            bs[m].append(statfn([r for i in dr for r in by[m].get(pids[i], [])]))
    out = {m: (float(pts[m]), float(np.nanpercentile(bs[m], 2.5)), float(np.nanpercentile(bs[m], 97.5))) for m in MODELS}
    mb = np.nanmean(np.array([bs[m] for m in MODELS], float), axis=0)
    out["mean"] = (float(np.mean([pts[m] for m in MODELS])), float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5)))
    return out


def show(tag, o, f="+.3f"):
    print(f"{tag:28s} " + "  ".join(f"{MN[m][:12]} {o[m][0]:{f}} [{o[m][1]:{f}},{o[m][2]:{f}}]" for m in MODELS)
          + f" | MEAN {o['mean'][0]:{f}} [{o['mean'][1]:{f}},{o['mean'][2]:{f}}]")


OUT = {}
for g in ("all", "conc", "diff"):
    for sig in ("XM", "XMf", "rea", "B1"):
        o = {m: (auc_on(sig, g)(D[m]),) for m in MODELS}
        print(f"AUROC {sig:4s} vs {g:4s}: " + "  ".join(f"{MN[m][:12]} {o[m][0]:.3f}" for m in MODELS))
        OUT[f"auc_{sig}_{g}"] = {m: o[m][0] for m in MODELS}
    for a, b in (("XM", "B1"), ("XM", "rea"), ("XMf", "B1"), ("XMf", "rea")):
        o = boot(lambda rows, a=a, b=b, g=g: auc_on(a, g)(rows) - auc_on(b, g)(rows)); OUT[f"d_{a}_{b}_{g}"] = o
        show(f"{a}-{b} on {g}", o)
# how often do other models share the concentrated error?
for m in MODELS:
    c = [r for r in D[m] if r["grp"] == "conc"]
    print(f"{MN[m]:16s} concentrated errors n={len(c)}: share with XM=0 (no other model agrees) {np.mean([r['XM'] == 0 for r in c]):.2f}, "
          f"XM>=0.5 {np.mean([r['XM'] >= 0.5 for r in c]):.2f}; correct instances XM=1 {np.mean([r['XM'] == 1 for r in D[m] if r['y'] == 1]):.2f}")
json.dump(OUT, open(os.path.join(HERE, "audit_crossmodel.json"), "w"), indent=1, default=float)
