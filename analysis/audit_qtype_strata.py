#!/usr/bin/env python3
"""Adversarial audit 2026-12-07, Y6: is REA-B1 (AUROC against RM correctness) driven by between-stratum differences?
Within-stratum AUROC counts only (correct, wrong) pairs from the same question type (or family); it equals the
n1*n0-weighted mean of per-stratum AUROCs. Pooled vs within-qtype vs within-family, REA-B1 with a cluster bootstrap
over instances (shared across models for the mean). CPU only. Run from the repository root like audit_second_pass.py."""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ADIR = HERE
src = open(os.path.join(ADIR, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
NBOOT = int(os.environ.get("NBOOT", "2000"))


def au_stats(s, y):
    s = np.asarray(s, float); y = np.asarray(y, int); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.0, 0
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    rk = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2), n1 * n0


def strat_au(rows, sig, key):
    num = den = 0.0
    groups = {}
    for r in rows:
        groups.setdefault(r[key] if key else 0, []).append(r)
    for g in groups.values():
        a, d = au_stats([r[sig] for r in g], [r["y"] for r in g]); num += a; den += d
    return num / den if den else np.nan


def diff(key):
    return lambda rows: strat_au(rows, "rea", key) - strat_au(rows, "B1", key)


D = {m: [r for r in P[m] if r["B1"] is not None] for m in MODELS}
rg = np.random.default_rng(0)
pids = sorted({r["pid"] for m in MODELS for r in D[m]})
by = {m: {} for m in MODELS}
for m in MODELS:
    for r in D[m]:
        by[m].setdefault(r["pid"], []).append(r)
draws = [rg.integers(0, len(pids), len(pids)) for _ in range(NBOOT)]
OUT = {}
for nm, key in (("pooled", None), ("within_qtype", "qt"), ("within_family", "fam"), ("within_answer_type", "at")):
    f = diff(key); pt = {m: f(D[m]) for m in MODELS}; bs = {m: [] for m in MODELS}
    for dr in draws:
        for m in MODELS:
            bs[m].append(f([r for i in dr for r in by[m].get(pids[i], [])]))
    o = {}
    for m in MODELS:
        b = np.array(bs[m]); o[m] = (pt[m], float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)),
                                     strat_au(D[m], "rea", key), strat_au(D[m], "B1", key))
    mb = np.mean(np.array([bs[m] for m in MODELS]), axis=0)
    o["mean"] = (float(np.mean(list(pt.values()))), float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5)))
    OUT[nm] = o
    print(f"{nm:20s} " + "  ".join(f"{MN[m][:12]} REA {o[m][3]:.3f} B1 {o[m][4]:.3f} d {o[m][0]:+.3f} [{o[m][1]:+.3f},{o[m][2]:+.3f}]" for m in MODELS)
          + f" | MEAN {o['mean'][0]:+.3f} [{o['mean'][1]:+.3f},{o['mean'][2]:+.3f}]")
json.dump(OUT, open(os.path.join(HERE, "audit_qtype_strata.json"), "w"), indent=1, default=float)
