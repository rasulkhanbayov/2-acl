#!/usr/bin/env python3
"""Red-flag M5, CPU part (2026-12-01): score each detector against the answer it certifies.

Table 3 scores every detector against RM correctness. B3 (agreement among the 8 SC samples at
temperature 0.7) and semantic entropy (SE, over the same samples) certify the SC answer, the
mode or median of those samples, not RM. Here each detector is scored against its own answer:

    REA          against RM correctness      (y)
    B3 and SE    against SC-mode correctness (sc)

and the paired difference AUROC(REA; y) - AUROC(B3 or SE; sc) is bootstrapped over instances,
per model and averaged over models (instances resampled jointly). The stored Table 3 values
(both against y) are reproduced first as a check. Rendering-0 scoring is in recompute_merged.json
section P. Writes rescore_sc_target.json.
Run from the repository root:  MODELS="7b 3b internvl m4 q32" NB=5000 python3 analysis/rescore_sc_target.py"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
for m in MODELS:
    for r in P[m]:
        r["m"] = m
stored = json.load(open(os.path.join(HERE, "recompute_merged.json")))
DET = ["B3", "SE"]


def rows(m, k):
    """Instances with baselines, a defined detector score and an SC answer (B3 needs >= 2 parseable samples)."""
    return [r for r in P[m] if r["has_bl"] and r.get(k) is not None and r.get("B3") is not None]


def boot2(recs_by_m, a, ya, b, yb, nb, seed=42):
    """Per-model AUROC(a; ya) - AUROC(b; yb) and their mean over models, resampling instance ids
    jointly across models. Returns ({m: (pt, lo, hi, p)}, mean (pt, lo, hi, p), n valid reps)."""
    ms = list(recs_by_m)
    ids = sorted(set().union(*[{r["pid"] for r in recs_by_m[m]} for m in ms])); ci = {c: i for i, c in enumerate(ids)}
    G = {}
    for m in ms:
        rr = recs_by_m[m]; ix = -np.ones(len(ids), int)
        for j, r in enumerate(rr):
            ix[ci[r["pid"]]] = j
        G[m] = (ix, np.array([r[a] for r in rr], float), np.array([r[ya] for r in rr], int),
                np.array([r[b] for r in rr], float), np.array([r[yb] for r in rr], int))

    def delta(m, sel):
        ix, xa, ta, xb, tb = G[m]
        if not (0 < ta[sel].sum() < len(sel) and 0 < tb[sel].sum() < len(sel)):
            return None
        return auroc(xa[sel], ta[sel]) - auroc(xb[sel], tb[sel])
    pt = {m: delta(m, np.arange(len(recs_by_m[m]))) for m in ms}
    rg = np.random.default_rng(seed); bs = {m: [] for m in ms}; bm = []
    for _ in range(nb):
        pick = rg.integers(0, len(ids), len(ids)); ds = []
        for m in ms:
            sel = G[m][0][pick]; sel = sel[sel >= 0]; d = delta(m, sel); bs[m].append(d)
            if d is not None:
                ds.append(d)
        bm.append(np.mean(ds) if len(ds) == len(ms) else None)

    def summ(p, x):
        x = np.array([v for v in x if v is not None]); lo, hi = np.percentile(x, [2.5, 97.5]); f0 = float(np.mean(x <= 0))
        return (float(p), float(lo), float(hi), float(min(1.0, 2 * min(f0, 1 - f0))))
    return ({m: summ(pt[m], bs[m]) for m in ms}, summ(np.mean(list(pt.values())), bm),
            int(sum(v is not None for v in bm)))


out = {"meta": dict(NB=NB, models=MODELS, seed=42, temperature=0.7), "reproduce": {}, "per_model": {}, "mean": {}}
ok = True
print("Reproduce Table 3 (REA minus B3/SE, both against RM correctness)")
for m in MODELS:
    for k in DET:
        rr = rows(m, k); s = stored["A"][m][k]
        a_rea, a_k = AU(rr, "rea", "y"), AU(rr, k, "y")
        same = len(rr) == s["n"] and abs(a_k - s["auroc"]) < 1e-12 and abs(a_rea - s["rea"]) < 1e-12
        ok &= same; out["reproduce"][f"{m}:{k}"] = dict(n=len(rr), rea=a_rea, det=a_k, matches_stored=bool(same))
        print(f"  {m:8s} {k}: n={len(rr)} REA {a_rea:.4f} {k} {a_k:.4f} | stored n={s['n']} {s['rea']:.4f}/{s['auroc']:.4f} -> {'OK' if same else 'MISMATCH'}")
if not ok:
    raise SystemExit("does not reproduce recompute_merged.json section A; stopping")

print(f"\nMatched targets: AUROC(REA; RM correct) - AUROC(X; SC correct), bootstrap {NB}")
tests = []
for k in DET:
    by_m = {m: rows(m, k) for m in MODELS}
    per, mean, nv = boot2(by_m, "rea", "y", k, "sc", NB)
    no_m4 = {m: v for m, v in by_m.items() if m != "m4"}
    _, mean4, nv4 = boot2(no_m4, "rea", "y", k, "sc", NB)
    out["mean"][k] = dict(all=mean, no_m4=mean4, valid_reps=nv, valid_reps_no_m4=nv4)
    for m in MODELS:
        rr = by_m[m]
        o = dict(n=len(rr), rm_acc=float(np.mean([r["y"] for r in rr])), sc_acc=float(np.mean([r["sc"] for r in rr])),
                 rea_vs_rm=AU(rr, "rea", "y"), det_vs_sc=AU(rr, k, "sc"), det_vs_rm=AU(rr, k, "y"),
                 rea_vs_sc=AU(rr, "rea", "sc"), d_matched=per[m],
                 d_table3=stored["A"][m][k]["d"], d_r0=stored["P"][m][k]["r0"])
        out["per_model"].setdefault(m, {})[k] = o; tests.append((m, k, per[m]))
        print(f"  {MN[m]:15s} {k}: SC acc {o['sc_acc']:.3f} RM acc {o['rm_acc']:.3f} | {k} vs SC {o['det_vs_sc']:.3f} (vs RM {o['det_vs_rm']:.3f}) "
              f"REA vs RM {o['rea_vs_rm']:.3f} | matched {fmt(per[m])} p={per[m][3]:.4f} | Table 3 {fmt(o['d_table3'])} | rendering-0 {fmt(o['d_r0'])}")
    print(f"  MEAN {k}: all {fmt(mean)} | without Gemma {fmt(mean4)}")
tests.sort(key=lambda t: t[2][3]); stop = False; out["holm"] = []
for i, (m, k, d) in enumerate(tests):
    thr = 0.05 / (len(tests) - i); rej = (not stop) and d[3] <= thr; stop = stop or not rej
    out["holm"].append(dict(m=m, k=k, p=d[3], thr=thr, reject=bool(rej)))
print("Holm over the", len(tests), "matched tests:", [(MN[h['m']], h['k'], round(h['p'], 4), 'REJECT' if h['reject'] else 'keep') for h in out["holm"]])
json.dump(out, open(os.path.join(HERE, "rescore_sc_target.json"), "w"), indent=1, default=float)
print("wrote rescore_sc_target.json")
