#!/usr/bin/env python3
"""Red-flag m2 (2026-12-04): the out-of-style split, paired on the paper's own instances. CPU only.

Data: build_oos_paired.py re-renders every instance of the three merged pools twice,
once with the dark theme held out (oosin) and once in the dark theme only (oosout); same data, question
and key. Runs: slurm/run_m2m3.sh -> results/{oosin,oosout}_{v}_{m}/seed0.jsonl.

Per model and split, with the paper's rules (recompute_merged.py head): single-render accuracy, RM
accuracy, RM minus single, AUROC of agreement (REA) and of token log-probability (B1) against RM
correctness, and REA minus B1. Shifts, out-of-style minus in-style, on the instances present in both:
  acc     single-render accuracy
  gain    RM minus single
  rea     AUROC of REA (each split against its own RM correctness)
  reab1   REA minus B1
Intervals: cluster bootstrap over instances (5000 resamples, seed 42), the same resampled instances for
every model; the mean over models averages per-model values. Holm over the 10 primary tests (gain and rea
shifts on five models).
Run from the repository root:
  MODELS="7b 3b internvl m4 q32" NB=5000 python3 analysis/analyze_m2_oos.py
Writes analysis/m2_oos.json.
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
import numpy as np

SPLITS = ("oosin", "oosout")
OUTJ = os.environ.get("OUT_JSON", os.path.join(HERE, "m2_oos.json"))


def boot(stat, D, nb=NB, seed=42):
    """stat(arrays, row_index) per model; instance bootstrap shared across models. Returns per-model and mean."""
    ms = list(D)
    allp = sorted(set().union(*[set(D[m]["pid"]) for m in ms])); gi = {p: i for i, p in enumerate(allp)}
    idx = {}
    for m in ms:
        a = -np.ones(len(allp), int)
        for j, p in enumerate(D[m]["pid"]):
            a[gi[p]] = j
        idx[m] = a

    def sel(m, cl):
        s = idx[m][cl]; return s[s >= 0]
    full = np.arange(len(allp))
    per = {m: stat(D[m], sel(m, full)) for m in ms}
    rg = np.random.default_rng(seed); bm = {m: [] for m in ms}; bmean = []
    for _ in range(nb):
        cl = rg.integers(0, len(allp), len(allp))
        vals = {m: stat(D[m], sel(m, cl)) for m in ms}
        for m in ms:
            bm[m].append(vals[m])
        bmean.append(float(np.mean(list(vals.values()))))

    def ci(pt, bs):
        bs = np.asarray(bs, float); lo, hi = np.percentile(bs, [2.5, 97.5])
        return (float(pt), float(lo), float(hi), float(min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))))
    return {m: ci(per[m], bm[m]) for m in ms}, ci(np.mean(list(per.values())), bmean)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


au = lambda s, y: auroc(s, y)
O = {"meta": dict(NB=NB, models=MODELS, region={"theme": ["dark_background"]})}
S = {m: {} for m in MODELS}
for m in MODELS:
    for t in SPLITS:
        recs = []
        for v in VS:
            d = f"results/{t}_{v}_{m}"
            r, drop = build(f"{d}/seed0.jsonl", f"data/rendeq_{v}_{t}/manifest.jsonl", None, v)
            recs += r
            O.setdefault("load", {})[f"{m}:{t}:{v}"] = dict(n=len(r), dropped=drop)
        S[m][t] = {r["pid"]: r for r in recs}
    main = {r["pid"]: r for r in P[m]}
    for t in SPLITS:                                   # same instances, same key as the paper's pools
        bad = [p for p, r in S[m][t].items() if p in main and r["truth"] != main[p]["truth"]]
        if bad:
            raise SystemExit(f"{m} {t}: key differs from the merged pool on {len(bad)} instances; stopping")
    dark = {t: float(np.mean([("dark_background" == x.get("theme")) for r in S[m][t].values() for x in r["styles"]])) for t in SPLITS}
    if dark["oosin"] != 0.0 or dark["oosout"] != 1.0:
        raise SystemExit(f"{m}: dark-theme share in/out = {dark}; stopping")

# ---- levels per split --------------------------------------------------------------------------------------
LV = {}
for t in SPLITS + ("main",):
    D = {}
    for m in MODELS:
        rr = list(S[m][t].values()) if t != "main" else P[m]
        rr = [r for r in rr if r["B1"] is not None]
        D[m] = dict(pid=[r["pid"] for r in rr], single=np.array([r["single"] for r in rr]), y=np.array([r["y"] for r in rr]),
                    rea=np.array([r["rea"] for r in rr]), b1=np.array([r["B1"] for r in rr]),
                    split=np.array([r["rea"] < 1 for r in rr], float))
    LV[t] = dict(
        gain=boot(lambda d, s: float(np.mean(d["y"][s] - d["single"][s])), D),
        reab1=boot(lambda d, s: au(d["rea"][s], d["y"][s]) - au(d["b1"][s], d["y"][s]), D),
        level={m: dict(n=len(D[m]["pid"]), single=float(D[m]["single"].mean()), rm=float(D[m]["y"].mean()),
                       rea=au(D[m]["rea"], D[m]["y"]), b1=au(D[m]["b1"], D[m]["y"]), disagree=float(D[m]["split"].mean()))
               for m in MODELS})
O["levels"] = LV

# ---- paired shifts, out-of-style minus in-style --------------------------------------------------------------
D = {}
for m in MODELS:
    ps = sorted(p for p in set(S[m]["oosin"]) & set(S[m]["oosout"])
                if S[m]["oosin"][p]["B1"] is not None and S[m]["oosout"][p]["B1"] is not None)
    g = lambda t, k: np.array([S[m][t][p][k] for p in ps], float)
    D[m] = dict(pid=ps, **{f"{k}_{t}": g(t, k) for t in SPLITS for k in ("single", "y", "rea", "B1")})
SH = dict(
    acc=boot(lambda d, s: float(np.mean(d["single_oosout"][s] - d["single_oosin"][s])), D),
    gain=boot(lambda d, s: float(np.mean((d["y_oosout"][s] - d["single_oosout"][s]) - (d["y_oosin"][s] - d["single_oosin"][s]))), D),
    rea=boot(lambda d, s: au(d["rea_oosout"][s], d["y_oosout"][s]) - au(d["rea_oosin"][s], d["y_oosin"][s]), D),
    reab1=boot(lambda d, s: (au(d["rea_oosout"][s], d["y_oosout"][s]) - au(d["B1_oosout"][s], d["y_oosout"][s]))
                            - (au(d["rea_oosin"][s], d["y_oosin"][s]) - au(d["B1_oosin"][s], d["y_oosin"][s])), D))
keys = [(k, m) for k in ("gain", "rea") for m in MODELS]
adj = holm([SH[k][0][m][3] for k, m in keys])
O["shift"] = SH; O["shift_n"] = {m: len(D[m]["pid"]) for m in MODELS}
O["holm"] = {f"{k}:{m}": a for (k, m), a in zip(keys, adj)}

print("\n== levels (per split): single, RM, RM-single, AUROC REA / B1, REA-B1, share of sets with disagreement")
for t in ("main",) + SPLITS:
    for m in MODELS:
        L = LV[t]["level"][m]
        print(f"  {t:6s} {MN.get(m, m):15s} n={L['n']:4d} single {L['single']:.3f} RM {L['rm']:.3f} gain {fmt(LV[t]['gain'][0][m])} "
              f"| REA {L['rea']:.3f} B1 {L['b1']:.3f} REA-B1 {fmt(LV[t]['reab1'][0][m])} | disagree {L['disagree']:.2f}")
    print(f"  {t:6s} MEAN gain {fmt(LV[t]['gain'][1])}  REA-B1 {fmt(LV[t]['reab1'][1])}")
print("\n== shifts, out-of-style minus in-style (paired); Holm over gain and rea on five models")
for k in ("acc", "gain", "rea", "reab1"):
    print(f"  {k:6s} " + " | ".join(f"{MN.get(m, m)} {fmt(SH[k][0][m])}" + (f" holm p={O['holm'][f'{k}:{m}']:.3f}" if f"{k}:{m}" in O["holm"] else "")
                                    for m in MODELS) + f" || MEAN {fmt(SH[k][1])}")
json.dump(O, open(OUTJ, "w"), indent=1, default=float)
print("wrote", OUTJ)
