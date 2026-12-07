#!/usr/bin/env python3
"""Red-flag m3 (2026-12-04): token-level aggregation (TTAug, Kaya et al. ICLR 2026) against the paper's
answer-level aggregation, on the paper's own instances. CPU only.

Runs (slurm/run_m2m3.sh, compute_token_agg.py):
  results/tl_{v}_{m}.jsonl     the 8 re-renderings decoded jointly (averaged next-token probabilities, greedy)
  results/tlpx_{v}_{m}.jsonl   the 8 mild pixel augmentations of rendering 0, decoded the same way
Answer-level counterparts come from the recompute_merged.py head: RM over the 8 re-renderings (P), RM over
the 8 pixel augmentations (PIX), rendering 0 alone (y0) and the mean single-render accuracy.

Accuracy of each answer under the paper's grading rule, on the instances present in all four arms. An
unparseable token-level answer counts as wrong, as an unparseable answer does everywhere else. Paired
differences:
  tok_vs_rm     token-level minus answer-level, re-renderings        (primary)
  rr_vs_px      token-level, re-renderings minus pixel augmentations (primary)
  tok_vs_r0     token-level over re-renderings minus rendering 0 alone
  pxtok_vs_pxrm token-level minus answer-level, pixel augmentations  (the comparison Kaya et al. report)
  interaction   tok_vs_rm minus pxtok_vs_pxrm
Detector: two label-free scores for the token-level answer, REA (agreement of the separate answers) and the
mean log averaged probability of the chosen tokens, AUROC against token-level correctness.
Intervals: cluster bootstrap over instances (5000 resamples, seed 42), resampled instances shared across
models; the mean over models averages per-model values. Holm over the primary tests on all models.
Run from the repository root:
  MODELS="7b 3b internvl m4 q32" NB=5000 python3 analysis/analyze_m3_tokagg.py
Writes analysis/m3_tokagg.json.
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
import numpy as np

OUTJ = os.environ.get("OUT_JSON", os.path.join(HERE, "m3_tokagg.json"))
TL_DIR = os.environ.get("TL_DIR", "results")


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


def tl_rows(kind, m):
    out = {}
    for v in VS:
        p = f"{TL_DIR}/{kind}_{v}_{m}.jsonl"
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
        rows = jl(p)
        if len(rows) != 350 or len({r["instance_id"] for r in rows}) != 350:
            raise SystemExit(f"{p}: {len(rows)} rows, expected 350 distinct instances")
        for r in rows:
            out[f"{v}:{r['instance_id']}"] = r
    return out


O = {"meta": dict(NB=NB, models=MODELS)}
D, LV = {}, {}
for m in MODELS:
    if not PIX[m]:
        raise SystemExit(f"{m}: no pixel-arm pools, cannot form the 2x2")
    TL, TX = tl_rows("tl", m), tl_rows("tlpx", m)
    g = {r["pid"]: r for r in PIX[m]}
    rr = [r for r in P[m] if r["pid"] in g and r["pid"] in TL and r["pid"] in TX]
    for r in rr:
        for k, src_ in (("tl", TL), ("tx", TX)):
            t = src_[r["pid"]]
            if t["answer_type"] != r["at"]:
                raise SystemExit(f"{m} {r['pid']}: answer type differs between runs")
            r[k] = correct(t["parsed_answer"], r["truth"], r["at"])
            r[k + "_unp"] = int(t["parsed_answer"] == UNP)
            r[k + "_conf"] = t["agg_logprob_mean"]
        vt, vp = valid([TL[r["pid"]]["parsed_answer"]], r["at"]), valid([r["pred"]], r["at"])
        r["tl_eq_rm"] = int(bool(vt) and bool(vp) and bool(agree(vt[0], vp[0], r["at"])))
        r["pxy"] = g[r["pid"]]["y"]
    D[m] = dict(pid=[r["pid"] for r in rr], **{k: np.array([float(r[k]) for r in rr])
                                               for k in ("y", "y0", "single", "tl", "tx", "pxy", "rea", "tl_conf")})
    LV[m] = dict(n=len(rr), dropped_vs_pool=len(P[m]) - len(rr), r0=float(np.mean([r["y0"] for r in rr])),
                 single=float(np.mean([r["single"] for r in rr])), rm=float(np.mean([r["y"] for r in rr])),
                 tok=float(np.mean([r["tl"] for r in rr])), px_rm=float(np.mean([r["pxy"] for r in rr])),
                 px_tok=float(np.mean([r["tx"] for r in rr])),
                 unparse_tok=float(np.mean([r["tl_unp"] for r in rr])), unparse_px_tok=float(np.mean([r["tx_unp"] for r in rr])),
                 tok_equals_rm=float(np.mean([r["tl_eq_rm"] for r in rr])))
O["levels"] = LV

mean = lambda a, b: (lambda d, s: float(np.mean(d[a][s] - d[b][s])))
SH = dict(tok_vs_rm=boot(mean("tl", "y"), D), rr_vs_px=boot(mean("tl", "tx"), D), tok_vs_r0=boot(mean("tl", "y0"), D),
          pxtok_vs_pxrm=boot(mean("tx", "pxy"), D),
          interaction=boot(lambda d, s: float(np.mean((d["tl"][s] - d["y"][s]) - (d["tx"][s] - d["pxy"][s]))), D),
          rm_rr_vs_px=boot(mean("y", "pxy"), D))
DET = dict(rea_minus_conf=boot(lambda d, s: auroc(d["rea"][s], d["tl"][s]) - auroc(d["tl_conf"][s], d["tl"][s]), D))
O["diff"] = SH; O["detector"] = DET
O["detector_levels"] = {m: dict(rea=auroc(D[m]["rea"], D[m]["tl"]), conf=auroc(D[m]["tl_conf"], D[m]["tl"])) for m in MODELS}
keys = [(k, m) for k in ("tok_vs_rm", "rr_vs_px") for m in MODELS]
adj = holm([SH[k][0][m][3] for k, m in keys])
O["holm"] = {f"{k}:{m}": a for (k, m), a in zip(keys, adj)}

print("\n== accuracy: rendering 0 | single | RM (answer) | token-level, re-renderings || pixel: RM (answer) | token-level")
for m in MODELS:
    L = LV[m]
    print(f"  {MN.get(m, m):15s} n={L['n']:4d} r0 {L['r0']:.3f} single {L['single']:.3f} RM {L['rm']:.3f} TOK {L['tok']:.3f} "
          f"|| px RM {L['px_rm']:.3f} px TOK {L['px_tok']:.3f} | TOK unparseable {L['unparse_tok']:.3f} px {L['unparse_px_tok']:.3f} "
          f"| TOK = RM {L['tok_equals_rm']:.3f}")
print("\n== paired differences (Holm over tok_vs_rm and rr_vs_px on all models)")
for k in SH:
    print(f"  {k:13s} " + " | ".join(f"{MN.get(m, m)} {fmt(SH[k][0][m])}" + (f" holm p={O['holm'][f'{k}:{m}']:.3f}" if f"{k}:{m}" in O["holm"] else "")
                                       for m in MODELS) + f" || MEAN {fmt(SH[k][1])}")
print("\n== detector for the token-level answer: AUROC of REA and of the averaged-probability confidence")
for m in MODELS:
    dl = O["detector_levels"][m]
    print(f"  {MN.get(m, m):15s} REA {dl['rea']:.3f} conf {dl['conf']:.3f} REA-conf {fmt(DET['rea_minus_conf'][0][m])}")
print(f"  MEAN REA-conf {fmt(DET['rea_minus_conf'][1])}")
json.dump(O, open(OUTJ, "w"), indent=1, default=float)
print("wrote", OUTJ)
