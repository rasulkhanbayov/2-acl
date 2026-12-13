#!/usr/bin/env python3
"""Adversarial audit, second pass (2026-12-07). CPU only, existing outputs only. Run from the repository root:
    MODELS="7b 3b internvl m4 q32" NB=10 python3 analysis/audit_second_pass.py
Y1  question-type confound in "both signals detect concentrated errors worse than diffuse ones":
    concentrated (L-hat=1) vs diffuse wrong modes, restricted to extremum questions (the only categorical type where
    wrong answers can spread), positives = correct extremum instances.
Y2  B1 - REA on concentrated errors averaged over models (power of the "1/5 models" verdict).
Y3  REA+B1 combination against the unseen-half label (does "complementary" survive without shared answers?).
Y4  RM - single accuracy on the five families without value labels (is the RM gain carried by labelled renderings?).
Y5  construction check: REA >= 1/2 on every concentrated wrong mode, REA < 1 on every diffuse one.
Same head as recompute_merged.py (matching, tolerance, drop rules identical)."""
import os, json
from collections import Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ADIR = HERE
src = open(os.path.join(ADIR, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
NBOOT = int(os.environ.get("NBOOT", "2000"))
OUTJ = {}


def au(s, y):
    s = np.asarray(s, float); y = np.asarray(y, int)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    rk = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def lh(r):
    v = valid(r["ans"], "categorical"); c = Counter(v); k = len(v)
    return (1 - c.get(fold(r["truth"]), 0) / k) / (c.most_common(1)[0][1] / k)


def boot(models_rows, statfn, nboot=NBOOT, seed=0):
    """models_rows: {m: rows}. statfn(rows)->float. Joint cluster bootstrap over pid (shared across models).
    Returns per-model (pt, lo, hi) and mean-over-models (pt, lo, hi)."""
    rg = np.random.default_rng(seed)
    pids = sorted({r["pid"] for rows in models_rows.values() for r in rows})
    by = {m: {} for m in models_rows}
    for m, rows in models_rows.items():
        for r in rows:
            by[m].setdefault(r["pid"], []).append(r)
    pts = {m: statfn(rows) for m, rows in models_rows.items()}
    bs = {m: [] for m in models_rows}
    for _ in range(nboot):
        dr = rg.integers(0, len(pids), len(pids))
        for m in models_rows:
            bs[m].append(statfn([r for i in dr for r in by[m].get(pids[i], [])]))
    out = {}
    for m in models_rows:
        b = np.array(bs[m], float); b = b[~np.isnan(b)]
        out[m] = (float(pts[m]), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
    mb = np.nanmean(np.array([bs[m] for m in models_rows], float), axis=0)
    out["mean"] = (float(np.mean([pts[m] for m in models_rows])), float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5)))
    return out


def show(tag, o):
    s = "  ".join(f"{MN.get(m, m)[:12]} {o[m][0]:+.3f} [{o[m][1]:+.3f},{o[m][2]:+.3f}]" for m in MODELS)
    print(f"{tag}: {s}  | MEAN {o['mean'][0]:+.3f} [{o['mean'][1]:+.3f},{o['mean'][2]:+.3f}]")


# ---------------------------------------------------------------- groups
CAT = {}
for m in MODELS:
    rows = [dict(r) for r in P[m] if r["at"] == "categorical" and r["B1"] is not None]
    for r in rows:
        r["grp"] = "pos" if r["y"] == 1 else ("conc" if np.isclose(lh(r), 1.0) else "diff")
    CAT[m] = rows

print("Question-type mix of wrong modes (conc / diff):")
OUTJ["qt_mix"] = {}
for m in MODELS:
    cc = Counter(r["qt"] for r in CAT[m] if r["grp"] == "conc"); dd = Counter(r["qt"] for r in CAT[m] if r["grp"] == "diff")
    OUTJ["qt_mix"][m] = dict(conc=dict(cc), diff=dict(dd))
    print(f"  {MN[m]:16s} conc {dict(cc)}  diff {dict(dd)}")

# Y5 construction check
print("\nY5 construction: min REA on concentrated wrong modes, max REA on diffuse ones")
OUTJ["Y5"] = {}
for m in MODELS:
    c = [r["rea"] for r in CAT[m] if r["grp"] == "conc"]; d = [r["rea"] for r in CAT[m] if r["grp"] == "diff"]
    OUTJ["Y5"][m] = dict(min_conc=min(c), max_diff=max(d), mean_conc=float(np.mean(c)), mean_diff=float(np.mean(d)))
    print(f"  {MN[m]:16s} conc min {min(c):.3f} mean {np.mean(c):.3f} | diff max {max(d):.3f} mean {np.mean(d):.3f}")


def gap(sig, qts=None):
    def f(rows):
        rr = [r for r in rows if qts is None or r["qt"] in qts]
        pos = [r[sig] for r in rr if r["grp"] == "pos"]
        a = {}
        for g in ("conc", "diff"):
            neg = [r[sig] for r in rr if r["grp"] == g]
            a[g] = au(pos + neg, [1] * len(pos) + [0] * len(neg)) if len(neg) >= 1 else np.nan
        return a["diff"] - a["conc"]
    return f


def one(sig, g, qts=None):
    def f(rows):
        rr = [r for r in rows if qts is None or r["qt"] in qts]
        pos = [r[sig] for r in rr if r["grp"] == "pos"]; neg = [r[sig] for r in rr if r["grp"] == g]
        return au(pos + neg, [1] * len(pos) + [0] * len(neg)) if neg else np.nan
    return f


# Y1 within extremum questions
EXT = {"extremum"}
print("\nY1 within extremum questions: counts (pos/conc/diff)")
for m in MODELS:
    c = Counter(r["grp"] for r in CAT[m] if r["qt"] in EXT)
    print(f"  {MN[m]:16s} {dict(c)}")
OUTJ["Y1"] = {}
for sig in ("rea", "B1"):
    for g in ("conc", "diff"):
        o = boot(CAT, one(sig, g, EXT)); OUTJ["Y1"][f"{sig}_{g}"] = o
        print(f"  {sig:4s} AUROC vs {g:4s} (extremum): " + "  ".join(f"{MN[m][:10]} {o[m][0]:.3f}" for m in MODELS) + f"  MEAN {o['mean'][0]:.3f}")
    o = boot(CAT, gap(sig, EXT)); OUTJ["Y1"][f"{sig}_gap"] = o
    show(f"  {sig:4s} diff-conc (extremum)", o)
    o = boot(CAT, gap(sig)); OUTJ["Y1"][f"{sig}_gap_all"] = o
    show(f"  {sig:4s} diff-conc (all cat.)", o)

# Y2 B1 - REA on concentrated errors, all categorical and extremum only
print("\nY2 B1 - REA on concentrated errors")


def b1_minus_rea(g, qts=None):
    def f(rows):
        return one("B1", g, qts)(rows) - one("rea", g, qts)(rows)
    return f


OUTJ["Y2"] = {}
for nm, q in (("all", None), ("extremum", EXT)):
    for g in ("conc", "diff"):
        o = boot(CAT, b1_minus_rea(g, q)); OUTJ["Y2"][f"{nm}_{g}"] = o
        show(f"  B1-REA on {g} ({nm})", o)

# Y3 combination against the unseen-half label
print("\nY3 REA+B1 combination, split-half (signals on one half, label = RM correctness of the other half)")
H = [(0, 1, 2, 3), (4, 5, 6, 7)]
OUTJ["Y3"] = {}
for m in MODELS:
    rows = []
    for r in P[m]:
        for a, b in [(0, 1), (1, 0)]:
            ra, pa = agg([r["ans"][i] for i in H[a]], r["at"]); _, pb = agg([r["ans"][i] for i in H[b]], r["at"])
            lps = [r["lps"][i] for i in H[a]]
            if ra is None or pb is None or any(x is None for x in lps):
                continue
            rows.append((r["pid"], ra, float(np.mean(lps)), correct(pa, r["truth"], r["at"]), correct(pb, r["truth"], r["at"])))
    cl = np.array([x[0] for x in rows]); rea = np.array([x[1] for x in rows]); b1 = np.array([x[2] for x in rows])
    res = {}
    for yk, j in (("shared", 3), ("unseen", 4)):
        y = np.array([float(x[j]) for x in rows])
        comb, _ = C.cv_auroc(rea, b1, y, cl)
        lo, hi = C.cluster_bootstrap_gain(rea, b1, y, cl)
        res[yk] = dict(rea=au(rea, y), b1=au(b1, y), comb=comb, gain=comb - au(b1, y), lo=lo, hi=hi)
    OUTJ["Y3"][m] = res
    print(f"  {MN[m]:16s} shared: B1 {res['shared']['b1']:.3f} comb {res['shared']['comb']:.3f} gain {res['shared']['gain']:+.3f} "
          f"[{res['shared']['lo']:+.3f},{res['shared']['hi']:+.3f}] | unseen: REA {res['unseen']['rea']:.3f} B1 {res['unseen']['b1']:.3f} "
          f"comb {res['unseen']['comb']:.3f} gain {res['unseen']['gain']:+.3f} [{res['unseen']['lo']:+.3f},{res['unseen']['hi']:+.3f}]")

# Y4 RM - single by value-label scope
print("\nY4 RM - single accuracy by value-label scope")
LABEL_FAMS = {"bar", "log_axis"}
print("  families:", sorted({r["fam"] for m in MODELS for r in P[m]}))


def rm_gain(rows):
    return float(np.mean([r["y"] - r["single"] for r in rows])) if rows else np.nan


OUTJ["Y4"] = {}
for nm, keep in (("no_labels", lambda f: f not in LABEL_FAMS), ("labels", lambda f: f in LABEL_FAMS)):
    sub = {m: [r for r in P[m] if keep(r["fam"])] for m in MODELS}
    o = boot(sub, rm_gain); OUTJ["Y4"][nm] = o
    show(f"  RM-single ({nm})", o)

json.dump(OUTJ, open(os.path.join(HERE, "audit_second_pass.json"), "w"), indent=1, default=float)
print("\nwrote audit_second_pass.json")
