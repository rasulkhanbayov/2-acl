#!/usr/bin/env python3
"""Recompute every pool-dependent number of the paper on the post-audit pools.
CPU only, no inference. Run from the repository root:

    python3 analysis/recompute_merged.py            # NB=5000 by default
    NB=500 python3 analysis/recompute_merged.py     # quick look

Pools (built by merge_pools.py, 2026-11-28): results/{v}_{m}_merged/ for
v in v4,v5,v6 and m in 7b,3b,internvl,m4 (m4 = google/gemma-3-12b-it), every model and baseline in
bf16, the answerability-fixed instances included. Pixel arm: results/{v}_aug_{m}_merged/.
Real-chart anchor: results/r2_real_{m}/ on data/rendeq_real_anchor_v2 (section Q). That anchor is
superseded. The paper's real-data numbers come from analysis/analyze_audit_gpu.py and b6q_tables.py
on the v3 anchor, so section Q is not used.

Every per-instance statistic is rebuilt here from the raw per-rendering rows (seed0.jsonl),
not read from score_predictions.py's output, so that one set of rules applies everywhere
(the scoring rules stated in the paper):
  * categorical answers match after trimming and case folding (agreement, RM, L-hat, B3-B5,
    pairwise rates), the rule grading already used;
  * numeric agreement is the share within tau of the median; RM is the median;
  * unparseable answers are dropped and instances with fewer than two parseable renderings
    are excluded;
  * B3-B5 agreement uses REA's own statistic on the stored answers (b*_answers);
  * semantic entropy is plain -H over B3's samples clustered with the grading rule;
  * the reliability target is Z = RM correctness, except where a section says otherwise.
The score files are used only as a cross-check (printed at the start).
Writes recompute_merged.json next to this script and prints a readable log.
"""
import json, os, sys
from collections import defaultdict, Counter
from itertools import combinations
import numpy as np

sys.path.insert(0, os.getcwd())
from rendereq_metrics import (auroc, cluster_bootstrap_auroc_diff, cluster_bootstrap_mean_diff,
                              rea_categorical, rea_numeric, rm_categorical, rm_numeric, ece)
from compute_semantic_entropy import cluster_answers
import rea_b1_combined as C

NB = int(os.environ.get("NB", 5000))
NB_SMALL = min(NB, 2000)
UNP = "__UNPARSEABLE__"
TAU, EPS = 0.05, 1e-9
MODELS = [m for m in os.environ.get("MODELS", "7b 3b internvl m4").split()]
MN = {"7b": "Qwen2.5-VL-7B", "3b": "Qwen2.5-VL-3B", "internvl": "InternVL2-8B", "m4": "Gemma-3-12B", "q32": "Qwen2.5-VL-32B", "ex": "EXAONE-4.5-33B", "ex256": "EXAONE-4.5-33B"}
VS = ["v4", "v5", "v6"]
SUF = os.environ.get("SUFFIX", "_merged")
OUT = {"meta": dict(NB=NB, models=MODELS, suffix=SUF)}
HERE = os.path.dirname(os.path.abspath(__file__))


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return None


def fold(a):
    return str(a).strip().lower()


def correct(pred, truth, at, tau=TAU):
    if pred is None or pred == UNP:
        return 0
    if at == "categorical":
        return int(fold(pred) == fold(truth))
    p, t = num(pred), num(truth)
    if p is None or t is None:
        return 0
    return int(abs(p - t) < 1e-6) if abs(t) < 1e-9 else int(abs(p - t) / abs(t) <= tau)


def valid(answers, at):
    """Parseable answers in rendering order: folded strings, or floats for numeric questions."""
    out = []
    for a in answers:
        if a is None or a == UNP:
            continue
        if at == "numeric":
            v = num(a)
            if v is not None:
                out.append(v)
        else:
            out.append(fold(a))
    return out


def agg(answers, at, tau=TAU, kmin=2):
    """(agreement, RM prediction) over parseable answers, or (None, None) below kmin."""
    v = valid(answers, at)
    if len(v) < kmin:
        return None, None
    if at == "numeric":
        return float(rea_numeric(v, tau=tau)), float(rm_numeric(v))
    return float(rea_categorical(v)), rm_categorical(v)


def agree(a, b, at, tau=TAU):
    if at == "numeric":
        return abs(a - b) / ((abs(a) + abs(b)) / 2 + EPS) <= tau
    return a == b


def pair_rate(answers, at, tau=TAU):
    v = valid(answers, at)
    if len(v) < 2:
        return None
    pr = list(combinations(range(len(v)), 2))
    return float(np.mean([agree(v[i], v[j], at, tau) for i, j in pr]))


def negH(answers, at):
    a = [x for x in (answers or []) if x not in (None, UNP)]
    if not a:
        return None
    cl = cluster_answers(a, at)
    n = sum(c for _, c in cl)
    p = np.array([c / n for _, c in cl])
    return float(np.sum(p * np.log(p)))


def fmt(t):
    pt, lo, hi = t[:3]
    return f"{pt:+.3f} [{lo:+.3f},{hi:+.3f}]{'*' if (lo > 0 or hi < 0) else ''}"


def raw_sets(path):
    """instance_id -> rows sorted by style_idx; later duplicates of (id, style_idx) replace earlier."""
    g = defaultdict(dict)
    for r in jl(path):
        g[r["instance_id"]][r["style_idx"]] = r
    return {k: [v[i] for i in sorted(v)] for k, v in g.items()}


def build(pred_path, manifest_path, bl_path, tag):
    key = {r["instance_id"]: r for r in jl(manifest_path)}
    bl = {r["instance_id"]: r for r in jl(bl_path)} if bl_path and os.path.exists(bl_path) else {}
    recs, dropped = [], 0
    for iid, rows in raw_sets(pred_path).items():
        inst = key[iid]; at = inst["answer"]["answer_type"]; tv = inst["answer"]["value"]
        ans = [r["parsed_answer"] for r in rows]
        rea, pred = agg(ans, at)
        if rea is None:
            dropped += 1
            continue
        v = valid(ans, at)
        per = [correct(x, tv, at) for x in v]
        lps = [r.get("mean_token_logprob") for r in rows]
        b = bl.get(iid, {})
        b3a = b.get("b3_answers") or []
        _, scp = agg(b3a, at, kmin=1)
        rec = dict(pid=f"{tag}:{iid}", ds=tag, iid=iid, fam=inst["family"], qt=inst["question"]["qtype"], at=at,
                   truth=tv, ans=ans, styles=[r["style"] for r in rows], lps=lps,
                   B1=None if any(x is None for x in lps) else float(np.mean(lps)),
                   rea=rea, pred=pred, y=correct(pred, tv, at), single=float(np.mean(per)), k=len(v),
                   y0=correct(ans[0], tv, at), B2=b.get("b2_verbalized_conf"),
                   B3=agg(b3a, at)[0], B4=agg(b.get("b4_answers") or [], at)[0],
                   B5=agg(b.get("b5_answers") or [], at)[0], B6=b.get("b6_p_true"),
                   B3x=b.get("b3_self_consistency"), SE=negH(b3a, at) if b3a else None,
                   sc=correct(scp, tv, at) if scp is not None else 0, has_bl=bool(b))
        rec["ysingle"] = int(rec["single"] > 0.5)
        recs.append(rec)
    return recs, dropped


SIG = [("B1", "B1 token log-prob"), ("B6", "B6 P(True)"), ("B2", "B2 verbalized"), ("B3", "B3 self-consistency"),
       ("B4", "B4 Khan et al."), ("B5", "B5 prompt ensemble"), ("SE", "Semantic entropy")]


def paired(recs, a, b, yk="y"):
    rr = [r for r in recs if r.get(a) is not None and r.get(b) is not None and r.get(yk) is not None]
    return ([r["pid"] for r in rr], np.array([r[a] for r in rr], float),
            np.array([r[b] for r in rr], float), np.array([r[yk] for r in rr], int))


def dA(recs, a, b, yk="y", nb=NB):
    pid, x, z, y = paired(recs, a, b, yk)
    return cluster_bootstrap_auroc_diff(pid, x, z, y, n_boot=nb)


def AU(recs, k, yk="y"):
    rr = [r for r in recs if r.get(k) is not None]
    return auroc([r[k] for r in rr], [r[yk] for r in rr])


def d_models(recs, a, b, yk="y", nb=NB, resample_models=False, seed=42):
    """Mean over models of each model's AUROC(a) - AUROC(b). Pooling instances across models
    would mix token log-probability scales, which differ by model, so cross-model summaries
    average per-model differences instead. Bootstrap: resample instances (shared across models),
    carrying every row of a resampled instance, since a model may give one instance several rows
    (the split-half check has one per direction); optionally also resample models (two-way).
    With one row per instance and model this selects the same rows, in the same order, as before."""
    ms = sorted({r["m"] for r in recs})
    rr = [r for r in recs if r.get(a) is not None and r.get(b) is not None and r.get(yk) is not None]
    cs = sorted({r["pid"] for r in rr}); ci_ = {c: i for i, c in enumerate(cs)}
    G = {}
    for m in ms:
        sub = [r for r in rr if r["m"] == m]
        cid = np.array([ci_[r["pid"]] for r in sub], int)
        order = np.argsort(cid, kind="stable")           # row indices grouped by instance
        cnt = np.bincount(cid, minlength=len(cs))
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(int)
        G[m] = (order, cnt, start, np.array([r[a] for r in sub], float), np.array([r[b] for r in sub], float),
                np.array([r[yk] for r in sub], int))

    def delta(m, cl):
        order, cnt, start, x, z, y = G[m]
        lens = cnt[cl]
        sel = order[np.repeat(start[cl] - np.cumsum(lens) + lens, lens) + np.arange(lens.sum())]
        if len(sel) < 2 or not 0 < y[sel].sum() < len(sel):
            return None
        return auroc(x[sel], y[sel]) - auroc(z[sel], y[sel])
    allc = np.arange(len(cs))
    per = {m: delta(m, allc) for m in ms}
    pt = float(np.mean([v for v in per.values() if v is not None]))
    rg = np.random.default_rng(seed); bs = []
    for _ in range(nb):
        cl = rg.integers(0, len(cs), len(cs))
        mm = [ms[i] for i in rg.integers(0, len(ms), len(ms))] if resample_models else ms
        ds_ = [delta(m, cl) for m in mm]
        ds_ = [v for v in ds_ if v is not None]
        if ds_:
            bs.append(np.mean(ds_))
    bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5]); f0 = float(np.mean(bs <= 0))
    return (pt, float(lo), float(hi), float(min(1.0, 2 * min(f0, 1 - f0)))), per


def dM(recs, a, b, nb=NB):
    rr = [r for r in recs if r.get(a) is not None and r.get(b) is not None]
    return cluster_bootstrap_mean_diff([r["pid"] for r in rr], np.array([float(r[a]) for r in rr]),
                                       np.array([float(r[b]) for r in rr]), n_boot=nb)


# ------------------------------------------------------------------------------ load
P, PIX, REAL = {}, {}, {}
OUT["load"] = {}
for m in MODELS:
    P[m] = []
    for v in VS:
        d = f"results/{v}_{m}{SUF}"
        recs, drop = build(f"{d}/seed0.jsonl", f"data/rendeq_{v}_merged/manifest.jsonl", f"{d}/baselines_seed0.jsonl", v)
        sc = {r["instance_id"]: r for r in jl(f"{d}/seed0_scored_full.jsonl")}
        same_y = np.mean([int(bool(sc[r["iid"]]["rm_correct"])) == r["y"] for r in recs if sc[r["iid"]].get("rm_correct") is not None])
        same_b1 = np.mean([abs(sc[r["iid"]]["mean_token_logprob"] - r["B1"]) < 1e-9 for r in recs
                           if r["B1"] is not None and sc[r["iid"]].get("mean_token_logprob") is not None])
        same_rea = np.mean([abs(sc[r["iid"]]["rea"] - r["rea"]) < 1e-9 for r in recs if sc[r["iid"]].get("rea") is not None])
        OUT["load"][f"{m}:{v}"] = dict(n=len(recs), dropped=drop, same_y=float(same_y), same_b1=float(same_b1), same_rea=float(same_rea))
        print(f"[load] {m} {v}: n={len(recs)} dropped(<2 parseable)={drop} | vs score file: rm_correct same {same_y:.3f}, "
              f"B1 same {same_b1:.3f}, REA same {same_rea:.3f}")
        P[m] += recs
    PIX[m] = []
    for v in VS:
        d = f"results/{v}_aug_{m}{SUF}"
        if os.path.exists(f"{d}/seed0.jsonl"):
            PIX[m] += build(f"{d}/seed0.jsonl", f"data/rendeq_{v}_aug_merged/manifest.jsonl", None, v)[0]
    if not PIX[m]:
        print(f"[load] {m}: no pixel-arm pools yet")
    d = f"results/r2_real_{m}"
    if os.path.exists(f"{d}/seed0.jsonl"):
        REAL[m] = build(f"{d}/seed0.jsonl", "data/rendeq_real_anchor_v2/manifest.jsonl", f"{d}/baselines_seed0.jsonl", "real")[0]
ALL = sum((P[m] for m in MODELS), [])
for m in MODELS:
    for r in P[m]:
        r["m"] = m

# ------------------------------------------------------------------------------ N. counts
OUT["N"] = {m: dict(n=len(P[m]), numeric=sum(r["at"] == "numeric" for r in P[m]),
                    has_baselines=sum(r["has_bl"] for r in P[m])) for m in MODELS}
print("\nN.", OUT["N"])

# ------------------------------------------------------------------------------ A. AUROC table
print(f"\nA. AUROC vs RM correctness, pooled v4-v6; REA minus each signal, cluster bootstrap {NB}")
OUT["A"] = {}
TESTS = []
for m in MODELS:
    y = [r["y"] for r in P[m]]
    OUT["A"][m] = dict(REA=dict(auroc=AU(P[m], "rea"), n=len(y), rm_acc=float(np.mean(y))))
    print(f"  {MN[m]}: REA {AU(P[m], 'rea'):.3f}  N={len(y)}  RM acc {np.mean(y):.3f}")
    for k, name in SIG + [("B3x", "B3 exact-string (old)")]:
        d = dA(P[m], "rea", k)
        pid, a, b, yy = paired(P[m], "rea", k)
        OUT["A"][m][k] = dict(auroc=auroc(b, yy), rea=auroc(a, yy), d=d, n=len(yy))
        if k != "B3x":
            TESTS.append((m, k, d))
        print(f"     {name:24s} {auroc(b, yy):.3f}   REA minus it {fmt(d)}  p={d[3]:.4f}  N={len(yy)}")
for k, _ in SIG:
    d, _ = d_models(ALL, "rea", k)
    OUT["A"]["mean_models_" + k] = dict(d=d)
    line = f"  MEAN over {len(MODELS)} models of REA minus {k}: {fmt(d)} p={d[3]:.4f}"
    if "m4" in MODELS:
        d3, _ = d_models([r for r in ALL if r["m"] != "m4"], "rea", k)
        OUT["A"]["mean_models3_" + k] = dict(d=d3)
        line += f" | 3 original models {fmt(d3)}"
    print(line)

# Holm over all REA-minus-baseline comparisons
TESTS.sort(key=lambda t: t[2][3])
OUT["Holm"] = []; stop = False
print(f"\nHolm over {len(TESTS)} pooled REA-minus-baseline comparisons (alpha 0.05)")
for i, (m, k, d) in enumerate(TESTS):
    thr = 0.05 / (len(TESTS) - i)
    ok = (not stop) and d[3] <= thr
    stop = stop or not ok
    OUT["Holm"].append(dict(m=m, k=k, d=d, thr=thr, reject=ok))
    print(f"  {MN[m]:14s} REA-{k:3s} {fmt(d)} p={d[3]:.4f} thr={thr:.4f} {'REJECT' if ok else 'keep'}")

# ------------------------------------------------------------------------------ B. accuracy
print("\nB. Accuracy: single-render, SC (B3 samples, same mode/median rule), RM")
OUT["B"] = {}
for m in MODELS:
    rr = P[m]; rb = [r for r in rr if r["has_bl"]]
    OUT["B"][m] = dict(single=float(np.mean([r["single"] for r in rr])), rm=float(np.mean([r["y"] for r in rr])),
                       sc=float(np.mean([r["sc"] for r in rb])), n=len(rr), n_sc=len(rb),
                       rm_minus_single=dM(rr, "y", "single"), rm_minus_sc=dM(rb, "y", "sc"),
                       sc_minus_single=dM(rb, "sc", "single"))
    o = OUT["B"][m]
    print(f"  {MN[m]}: single {o['single']:.3f} SC {o['sc']:.3f} RM {o['rm']:.3f} | RM-single {fmt(o['rm_minus_single'])} "
          f"| RM-SC {fmt(o['rm_minus_sc'])} | SC-single {fmt(o['sc_minus_single'])}")

# ------------------------------------------------------------------------------ C. combination
print("\nC. 5-fold CV logistic REA+B1 vs B1 alone (refit-in-bootstrap CI, 300 reps)")
OUT["C"] = {}
for m in MODELS:
    rr = [r for r in P[m] if r["B1"] is not None]
    rea = np.array([r["rea"] for r in rr]); b1 = np.array([r["B1"] for r in rr])
    y = np.array([float(r["y"]) for r in rr]); cl = np.array([r["pid"] for r in rr])
    comb, _ = C.cv_auroc(rea, b1, y, cl)
    lo, hi = C.cluster_bootstrap_gain(rea, b1, y, cl)
    OUT["C"][m] = dict(b1=auroc(b1, y), comb=comb, gain=comb - auroc(b1, y), lo=lo, hi=hi)
    print(f"  {MN[m]}: B1 {auroc(b1, y):.3f} REA+B1 {comb:.3f} gain {comb - auroc(b1, y):+.3f} [{lo:+.3f},{hi:+.3f}]")

# ------------------------------------------------------------------------------ D. concentrated vs diffuse
print(f"\nD. Wrong-mode categorical instances: L-hat, and concentrated (L-hat=1) vs diffuse, scored against correct ones")
OUT["D"] = {}


def lhat(r):
    v = valid(r["ans"], "categorical")
    c = Counter(v); k = len(v)
    beta = c.most_common(1)[0][1] / k
    return (1 - c.get(fold(r["truth"]), 0) / k) / beta


def d_split(rows):
    pos = [r for r in rows if r["y"] == 1 and r["B1"] is not None]
    wm = [r for r in rows if r["y"] == 0 and r["B1"] is not None]
    for r in wm:
        r["L"] = lhat(r)
    conc = [r for r in wm if np.isclose(r["L"], 1.0)]
    dif = [r for r in wm if not np.isclose(r["L"], 1.0)]
    o = dict(n_pos=len(pos), n_conc=len(conc), n_diff=len(dif),
             L_median=float(np.median([r["L"] for r in wm])) if wm else None,
             share_L1=len(conc) / len(wm) if wm else None)
    for name, neg in [("conc", conc), ("diff", dif)]:
        if not neg:
            continue
        rr = pos + neg
        o[name] = dict(rea=AU(rr, "rea"), b1=AU(rr, "B1"), b1_minus_rea=dA(rr, "B1", "rea"))
    return o


for m in MODELS:
    o = d_split([r for r in P[m] if r["at"] == "categorical"])
    OUT["D"][m] = o
    print(f"  {MN[m]}: pos {o['n_pos']} conc {o['n_conc']} diffuse {o['n_diff']} | median L {o['L_median']:.2f} share L=1 {o['share_L1']:.2f}"
          + "".join(f" | {n}: REA {o[n]['rea']:.3f} B1 {o[n]['b1']:.3f} B1-REA {fmt(o[n]['b1_minus_rea'])}" for n in ["conc", "diff"] if n in o))
pooled = {}
for name in ["conc", "diff"]:
    rr = []
    for m in MODELS:
        cat = [r for r in P[m] if r["at"] == "categorical" and r["B1"] is not None]
        for r in cat:
            if r["y"] == 0:
                r["L"] = lhat(r)
        rr += [r for r in cat if r["y"] == 1 or (np.isclose(r["L"], 1.0) == (name == "conc"))]
    pooled[name] = d_models(rr, "B1", "rea")[0]
OUT["D"]["mean_models"] = pooled
print(f"  MEAN over models: conc B1-REA {fmt(pooled['conc'])} | diffuse B1-REA {fmt(pooled['diff'])}")

# ------------------------------------------------------------------------------ E. per family, two-way bootstrap
print(f"\nE. Per family: mean over models of per-model AUROC, REA minus B1 with a two-way (model x instance) bootstrap {NB}")
OUT["E"] = {}
for fam in sorted({r["fam"] for r in ALL}):
    rr = [r for r in ALL if r["fam"] == fam and r["B1"] is not None]
    d, per = d_models(rr, "rea", "B1", resample_models=True)
    pm = {m: dict(rea=AU([r for r in rr if r["m"] == m], "rea"), b1=AU([r for r in rr if r["m"] == m], "B1"),
                  acc=float(np.mean([r["y"] for r in rr if r["m"] == m]))) for m in MODELS}
    OUT["E"][fam] = dict(rea=float(np.mean([pm[m]["rea"] for m in MODELS])), b1=float(np.mean([pm[m]["b1"] for m in MODELS])),
                         d=d, per_model=pm, n=len(rr))
    print(f"  {fam:12s} REA {OUT['E'][fam]['rea']:.3f} B1 {OUT['E'][fam]['b1']:.3f} REA-B1 {fmt(d)} | "
          + " ".join(f"{m} {pm[m]['rea']:.2f}/{pm[m]['b1']:.2f}" for m in MODELS))

# ------------------------------------------------------------------------------ F. calibration
print("\nF. ECE after min-max normalization (10 bins) vs RM correctness, bootstrap CI")
OUT["F"] = {}
for m in MODELS:
    OUT["F"][m] = {}
    for k, name in [("rea", "REA")] + SIG:
        rr = [r for r in P[m] if r.get(k) is not None]
        x = np.array([r[k] for r in rr], float); y = np.array([r["y"] for r in rr])
        xn = (x - x.min()) / (x.max() - x.min() + 1e-12)
        e = ece(xn, y); rg = np.random.default_rng(42)
        bs = [ece(xn[i], y[i]) for i in (rg.integers(0, len(y), len(y)) for _ in range(NB_SMALL))]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        OUT["F"][m][k] = (e, float(lo), float(hi))
    rr = P[m]; x = np.array([r["rea"] for r in rr]); y = np.array([r["y"] for r in rr])
    xn = (x - x.min()) / (x.max() - x.min()); bins = np.linspace(0, 1, 11); rows = []
    for i in range(10):
        msk = (xn >= bins[i]) & (xn <= bins[i + 1]) if i == 0 else (xn > bins[i]) & (xn <= bins[i + 1])
        rows.append((round((bins[i] + bins[i + 1]) / 2, 2), float(y[msk].mean()) if msk.sum() else None, int(msk.sum())))
    OUT["F"][m]["bins_rm"] = rows
    print(f"  {MN[m]}: " + "  ".join(f"{k} {OUT['F'][m][k][0]:.3f}" for k in ["rea"] + [s for s, _ in SIG]))

# ------------------------------------------------------------------------------ G. K ablation
print("\nG. K ablation (first K renderings), target fixed at RM correctness at K=8")
OUT["G"] = {}
for m in MODELS:
    res = {}
    for K in [1, 2, 4, 8]:
        reas, rms = [], []
        for r in P[m]:
            v = valid(r["ans"][:K], r["at"])
            if not v:
                reas.append(0.0); rms.append(0); continue
            if r["at"] == "numeric":
                reas.append(float(rea_numeric(v)) if len(v) >= 2 else 1.0); pred = float(rm_numeric(v))
            else:
                reas.append(float(rea_categorical(v))); pred = rm_categorical(v)
            rms.append(correct(pred, r["truth"], r["at"]))
        res[K] = (np.array(reas), np.array(rms, float))
    y = np.array([r["y"] for r in P[m]]); cl = [r["pid"] for r in P[m]]
    assert abs(res[8][1].mean() - y.mean()) < 1e-9
    tab = {K: dict(auroc=auroc(res[K][0], y), rm=float(res[K][1].mean())) for K in res}
    dAK = cluster_bootstrap_auroc_diff(cl, res[8][0], res[2][0], y, n_boot=NB_SMALL)
    dRK = cluster_bootstrap_mean_diff(cl, res[8][1], res[2][1], n_boot=NB_SMALL)
    d12 = cluster_bootstrap_mean_diff(cl, res[2][1], res[1][1], n_boot=NB_SMALL)
    fa = (tab[4]["auroc"] - tab[2]["auroc"]) / (tab[8]["auroc"] - tab[2]["auroc"])
    fr = (tab[4]["rm"] - tab[2]["rm"]) / (tab[8]["rm"] - tab[2]["rm"])
    OUT["G"][m] = dict(tab=tab, dA=dAK, dR=dRK, d_rm_k2_minus_k1=d12, frac4_auroc=fa, frac4_rm=fr)
    print(f"  {MN[m]}: " + "  ".join(f"K={K} AUROC {tab[K]['auroc']:.3f} RM {tab[K]['rm']:.3f}" for K in tab)
          + f" | RM K2-K1 {fmt(d12)} | K4 share AUROC {fa:.0%} RM {fr:.0%}")

# ------------------------------------------------------------------------------ H. pairwise
print("\nH. Modal vs pairwise agreement")
OUT["H"] = {}
for m in MODELS:
    for r in P[m]:
        r["pair"] = pair_rate(r["ans"], r["at"])
    d = dA(P[m], "pair", "rea", nb=NB_SMALL)
    gap = float(np.mean([r["rea"] - r["pair"] for r in P[m]]))
    dpb = dA(P[m], "pair", "B1", nb=NB_SMALL)
    OUT["H"][m] = dict(modal=AU(P[m], "rea"), pair=AU(P[m], "pair"), d_pair_minus_modal=d, mean_gap=gap,
                       b1=AU(P[m], "B1"), d_pair_minus_b1=dpb)
    print(f"  {MN[m]}: modal {AU(P[m], 'rea'):.3f} pair {AU(P[m], 'pair'):.3f} pair-modal {fmt(d)} mean gap {gap:.3f} | pair-B1 {fmt(dpb)}")

# ------------------------------------------------------------------------------ I. tau
print("\nI. Tolerance tau: REA, B1 and RM accuracy at tau")
OUT["I"] = {}
for m in MODELS:
    OUT["I"][m] = {}
    for tau in [0.01, 0.02, 0.05, 0.10]:
        rr = []
        for r in P[m]:
            if r["B1"] is None:
                continue
            rea, pred = agg(r["ans"], r["at"], tau=tau)
            rr.append(dict(pid=r["pid"], rea=rea, B1=r["B1"], y=correct(pred, r["truth"], r["at"], tau=tau)))
        d = dA(rr, "rea", "B1", nb=NB_SMALL)
        OUT["I"][m][str(tau)] = dict(rea=AU(rr, "rea"), b1=AU(rr, "B1"), d=d, rm_acc=float(np.mean([r["y"] for r in rr])))
        print(f"  {MN[m]} tau={tau:.0%}: REA {AU(rr, 'rea'):.3f} B1 {AU(rr, 'B1'):.3f} REA-B1 {fmt(d)}")

# ------------------------------------------------------------------------------ J. pixel arm
print("\nJ. Exact re-rendering vs pixel augmentation of rendering 0 (same instances), target = rendering-0 correctness")
OUT["J"] = {}
for m in MODELS:
    if not PIX[m]:
        continue
    g = {r["pid"]: r for r in PIX[m]}
    rr = [dict(pid=r["pid"], ds=r["ds"], rea=r["rea"], aug=g[r["pid"]]["rea"], vse=negH(g[r["pid"]]["ans"], r["at"]),
               y0=r["y0"], rm=r["y"], rmaug=g[r["pid"]]["y"]) for r in P[m] if r["pid"] in g]
    o = dict(n=len(rr), rea_rr=AU(rr, "rea", "y0"), rea_aug=AU(rr, "aug", "y0"), vse=AU(rr, "vse", "y0"),
             d_common=dA(rr, "rea", "aug", "y0"), d_vse=dA(rr, "rea", "vse", "y0"),
             rm_rr=float(np.mean([r["rm"] for r in rr])), rm_aug=float(np.mean([r["rmaug"] for r in rr])),
             d_acc=dM(rr, "rm", "rmaug"), r0_acc=float(np.mean([r["y0"] for r in rr])),
             per_v={v: dict(d_common=dA([r for r in rr if r["ds"] == v], "rea", "aug", "y0", nb=NB_SMALL),
                            d_acc=dM([r for r in rr if r["ds"] == v], "rm", "rmaug", nb=NB_SMALL)) for v in VS})
    OUT["J"][m] = o
    print(f"  {MN[m]} N={o['n']}: REA re-render {o['rea_rr']:.3f} pixel {o['rea_aug']:.3f} diff {fmt(o['d_common'])} | "
          f"SemEnt pixel {o['vse']:.3f} REA minus it {fmt(o['d_vse'])} | RM acc {o['rm_rr']:.3f} vs {o['rm_aug']:.3f} {fmt(o['d_acc'])}")

# ------------------------------------------------------------------------------ K. evaluation pitfall
print("\nK. Pitfall: target single_acc>0.5 versus RM correctness, and leave-one-render-out")
OUT["K"] = {}
for m in MODELS:
    rr = P[m]
    cat = [r for r in rr if r["at"] == "categorical"]; low = [r for r in cat if r["rea"] <= 0.5]
    neg = [r for r in rr if r["ysingle"] == 0]; negfixed = [r for r in neg if r["rea"] <= 0.5]
    lowall = [r for r in rr if r["rea"] <= 0.5]
    d_s = dA(rr, "rea", "B1", "ysingle")
    o = dict(cat_low=len(low), cat_low_pos=sum(r["ysingle"] for r in low), neg=len(neg), negfixed=len(negfixed),
             rm_correct_among_low=float(np.mean([r["y"] for r in lowall])) if lowall else None,
             rea_single=AU(rr, "rea", "ysingle"), b1_single=AU(rr, "B1", "ysingle"), d_single=d_s,
             disagree=sum(r["ysingle"] != r["y"] for r in rr), n=len(rr))
    L = []
    for r in rr:
        v_idx = [(i, a) for i, a in enumerate(r["ans"]) if a not in (None, UNP)]
        for i, a in v_idx:
            lp = r["lps"][i]
            if lp is None:
                continue
            vi = valid([a], r["at"])
            if not vi:
                continue
            oth = valid([x for j, x in v_idx if j != i], r["at"])
            if len(oth) < 2:
                continue
            sup = float(np.mean([agree(vi[0], z, r["at"]) for z in oth]))
            L.append((r["pid"], sup, lp, correct(a, r["truth"], r["at"])))
    pid, sup, b1, y = zip(*L)
    o.update(loo_n=len(L), loo_support=auroc(sup, y), loo_b1=auroc(b1, y),
             loo_d=cluster_bootstrap_auroc_diff(list(pid), np.array(sup), np.array(b1), np.array(y), n_boot=NB_SMALL))
    OUT["K"][m] = o
    print(f"  {MN[m]}: single-target REA {o['rea_single']:.3f} B1 {o['b1_single']:.3f} diff {fmt(d_s)} | targets disagree "
          f"{o['disagree']}/{o['n']} | cat REA<=.5: {len(low)} (pos {o['cat_low_pos']}) | LOO support {o['loo_support']:.3f} "
          f"B1 {o['loo_b1']:.3f} diff {fmt(o['loo_d'])}")
OUT["K"]["mean_models_d_single"] = d_models(ALL, "rea", "B1", "ysingle")[0]
OUT["K"]["mean_models_d_rm"] = d_models(ALL, "rea", "B1", "y")[0]
print(f"  MEAN over models REA-B1: single-render-majority target {fmt(OUT['K']['mean_models_d_single'])} | "
      f"RM target {fmt(OUT['K']['mean_models_d_rm'])}")

# ------------------------------------------------------------------------------ L. data audit
print("\nL. Data audit on the merged manifests")
OUT["L"] = {}
for v in VS:
    man = jl(f"data/rendeq_{v}_merged/manifest.jsonl")
    libs = Counter(); fb = both = nimg = missing = 0; nstyles = []
    for mm in man:
        s = set(); st_set = set()
        for x in mm["renderings"]:
            st = x["style"]; libs[st["library"]] += 1; s.add(st["library"]); nimg += 1
            fb += bool(st.get("library_fallback_from"))
            st_set.add(json.dumps(st, sort_keys=True))
            missing += not os.path.exists(os.path.join(mm["image_dir"], x["image"]))
        both += len(s) > 1; nstyles.append(len(st_set))
    OUT["L"][v] = dict(n_inst=len(man), n_render=nimg, matplotlib=libs["matplotlib"], plotly=libs["plotly"],
                       plotly_share=libs["plotly"] / nimg, fallbacks=fb, both_libs=both, missing_images=missing,
                       min_distinct_styles=min(nstyles), numeric=sum(mm["answer"]["answer_type"] == "numeric" for mm in man))
    print(f"  {v}: {OUT['L'][v]}")

# ------------------------------------------------------------------------------ M. answer type
print("\nM. REA minus B1 by answer type")
OUT["M"] = {}
for m in MODELS:
    OUT["M"][m] = {}
    for at in ["categorical", "numeric"]:
        rr = [r for r in P[m] if r["at"] == at]
        d = dA(rr, "rea", "B1")
        OUT["M"][m][at] = dict(n=len(rr), rea=AU(rr, "rea"), b1=AU(rr, "B1"), d=d, acc=float(np.mean([r["y"] for r in rr])))
        print(f"  {MN[m]:14s} {at:11s} n={len(rr):4d} REA {AU(rr, 'rea'):.3f} B1 {AU(rr, 'B1'):.3f} REA-B1 {fmt(d)}")

# ------------------------------------------------------------------------------ R. per-instantiation runs
print("\nR. Per run (model x instantiation): * = CI excludes zero")
OUT["R"] = {}
for m in MODELS:
    for v in VS:
        rr = [r for r in P[m] if r["ds"] == v]; rb = [r for r in rr if r["has_bl"]]
        o = dict(rm_single=dM(rr, "y", "single", NB_SMALL), rm_sc=dM(rb, "y", "sc", NB_SMALL),
                 rea_b3=dA(rr, "rea", "B3", nb=NB_SMALL), rea_b1=dA(rr, "rea", "B1", nb=NB_SMALL),
                 rea_b6=dA(rr, "rea", "B6", nb=NB_SMALL), rea_se=dA(rr, "rea", "SE", nb=NB_SMALL))
        OUT["R"][f"{m}:{v}"] = o
        print(f"  {MN[m]:14s} {v}: " + " ".join(f"{k} {fmt(x)}" for k, x in o.items()))

# ------------------------------------------------------------------------------ O. RFR
OUT["O"] = {m: dict(rfr=float(np.mean([r["rea"] < 1 for r in P[m]])),
                    per_v={v: float(np.mean([r["rea"] < 1 for r in P[m] if r["ds"] == v])) for v in VS}) for m in MODELS}
print("\nO. Render-flip rate:", {m: round(o["rfr"], 3) for m, o in OUT["O"].items()})

# ------------------------------------------------------------------------------ P. rendering-0 target
print("\nP. Fixed-image baselines: REA minus X against RM correctness and against rendering-0 correctness")
OUT["P"] = {}
for m in MODELS:
    OUT["P"][m] = {}
    for k in ["B2", "B3", "B4", "B5", "B6", "SE"]:
        o = dict(rm=dA(P[m], "rea", k, "y", NB_SMALL), r0=dA(P[m], "rea", k, "y0", NB_SMALL))
        OUT["P"][m][k] = o
        print(f"  {MN[m]:14s} REA-{k}: RM {fmt(o['rm'])}  r0 {fmt(o['r0'])}")

# ------------------------------------------------------------------------------ Q. real-chart anchor
print("\nQ. Real-chart anchor (PlotQA tables, bar + line, re-rendered by RENDEQ)")
OUT["Q"] = {}
for m in MODELS:
    if m not in REAL:
        continue
    rr = REAL[m]; rb = [r for r in rr if r["has_bl"]]
    o = dict(n=len(rr), single=float(np.mean([r["single"] for r in rr])), rm=float(np.mean([r["y"] for r in rr])),
             sc=float(np.mean([r["sc"] for r in rb])), rm_minus_single=dM(rr, "y", "single"), rm_minus_sc=dM(rb, "y", "sc"),
             rea=AU(rr, "rea"), sig={k: dict(auroc=AU(rr, k), d=dA(rr, "rea", k)) for k, _ in SIG})
    OUT["Q"][m] = o
    print(f"  {MN[m]} N={o['n']}: single {o['single']:.3f} SC {o['sc']:.3f} RM {o['rm']:.3f} RM-single {fmt(o['rm_minus_single'])} "
          f"RM-SC {fmt(o['rm_minus_sc'])} | REA {o['rea']:.3f} " + " ".join(f"{k} {x['auroc']:.3f} ({fmt(x['d'])})" for k, x in o['sig'].items()))
syn_bl = {}
for m in MODELS:
    rr = [r for r in P[m] if r["fam"] in ("bar", "line")]
    syn_bl[m] = dict(n=len(rr), rea=AU(rr, "rea"), b1=AU(rr, "B1"), rm=float(np.mean([r["y"] for r in rr])),
                     single=float(np.mean([r["single"] for r in rr])))
OUT["Q"]["synthetic_bar_line"] = syn_bl
print("  synthetic bar+line for comparison:", {m: {k: round(v, 3) for k, v in o.items()} for m, o in syn_bl.items()})

# ------------------------------------------------------------------------------ S. held-fixed ablation
print(f"\nS. Factor held fixed within a set (K=4, each subset scored against its own RM@4), bootstrap {NB}")
OUT["S"] = {}
for factor, fams in [("library", None), ("bar_labels", {"bar", "log_axis"})]:
    OUT["S"][factor] = {}
    for m in MODELS:
        rg = np.random.default_rng(0); rows = []
        for r in P[m]:
            if fams and r["fam"] not in fams:
                continue
            lv = [str(s.get(factor)) for s in r["styles"]]; levels = sorted(set(lv))
            if len(levels) != 2:
                continue
            idx = {L_: [i for i, x in enumerate(lv) if x == L_] for L_ in levels}
            if min(len(x) for x in idx.values()) < 2 or max(len(x) for x in idx.values()) < 4:
                continue
            fx, vr, fa, va = [], [], [], []
            for _ in range(5):
                big = [L_ for L_ in levels if len(idx[L_]) >= 4]; L0 = big[rg.integers(len(big))]
                f_idx = rg.choice(idx[L0], 4, replace=False)
                v_idx = np.concatenate([rg.choice(idx[L_], 2, replace=False) for L_ in levels])
                rf, mf = agg([r["ans"][i] for i in f_idx], r["at"]); rv, mv = agg([r["ans"][i] for i in v_idx], r["at"])
                if rf is None or rv is None:
                    break
                fx.append(rf); vr.append(rv); fa.append(correct(mf, r["truth"], r["at"])); va.append(correct(mv, r["truth"], r["at"]))
            if len(fx) == 5:
                rows.append((fx, vr, fa, va))
        F_ = np.array([x[0] for x in rows]); V_ = np.array([x[1] for x in rows])
        FA = np.array([x[2] for x in rows]); VA = np.array([x[3] for x in rows]); n = len(rows)

        def stat(i):
            return np.mean([auroc(V_[i, k], VA[i, k]) - auroc(F_[i, k], FA[i, k]) for k in range(5)])
        pt = stat(np.arange(n)); bs = []
        for _ in range(NB):
            i = rg.integers(0, n, n)
            if all(0 < VA[i, k].sum() < n and 0 < FA[i, k].sum() < n for k in range(5)):
                bs.append(stat(i))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        da = VA.mean(1) - FA.mean(1); bsa = [da[rg.integers(0, n, n)].mean() for _ in range(NB)]
        o = dict(n=n, auroc_varied=float(np.mean([auroc(V_[:, k], VA[:, k]) for k in range(5)])),
                 auroc_fixed=float(np.mean([auroc(F_[:, k], FA[:, k]) for k in range(5)])),
                 d_auroc=(float(pt), float(lo), float(hi)), acc_varied=float(VA.mean()), acc_fixed=float(FA.mean()),
                 d_acc=(float(da.mean()), float(np.percentile(bsa, 2.5)), float(np.percentile(bsa, 97.5))))
        OUT["S"][factor][m] = o
        print(f"  {factor:10s} {MN[m]:14s} n={n} AUROC varied {o['auroc_varied']:.3f} fixed {o['auroc_fixed']:.3f} "
              f"fixed-minus-varied {-pt:+.3f} | varied-minus-fixed {fmt(o['d_auroc'])} | RM@4 acc diff {fmt(o['d_acc'])}")

# ------------------------------------------------------------------------------ T. style-factor lifts
print("\nT. Style-factor lift = cross-level minus within-level pairwise disagreement, applicable families only")
APPLIES = {"library": None, "palette": None, "theme": None, "gridlines": None, "aspect_ratio": None,
           "font_scale": None, "dpi": None, "tick_density": None, "legend_loc": None,
           "bar_labels": {"bar", "log_axis"}, "bar_orient": {"bar", "log_axis", "grouped_bar", "stacked_bar"},
           "bar_sort": {"bar", "log_axis", "grouped_bar", "stacked_bar"}, "stack_order": {"stacked_bar"},
           "pie_start_angle": {"pie"}, "pie_explode": {"pie"}, "line_style": {"line"},
           "marker": {"line", "scatter"}, "axis_zero": {"bar", "grouped_bar", "stacked_bar", "line"}}
OUT["T"] = {}
for f, fams in APPLIES.items():
    per_m = {}; allv = []
    for m in MODELS:
        lifts = []
        for r in P[m]:
            if fams is not None and r["fam"] not in fams:
                continue
            lv = [json.dumps(s.get(f)) for s in r["styles"]]
            if len(set(lv)) < 2:
                continue
            vals = [None if a in (None, UNP) else (valid([a], r["at"]) or [None])[0] for a in r["ans"]]
            c = [0, 0]; w = [0, 0]
            for i, j in combinations(range(len(lv)), 2):
                if vals[i] is None or vals[j] is None:
                    continue
                d = int(not agree(vals[i], vals[j], r["at"]))
                if lv[i] != lv[j]:
                    c[0] += d; c[1] += 1
                else:
                    w[0] += d; w[1] += 1
            if c[1] and w[1]:
                lifts.append((r["pid"], c[0] / c[1] - w[0] / w[1]))
        per_m[m] = float(np.mean([x for _, x in lifts])) if lifts else None
        allv += lifts
    pids = sorted({p for p, _ in allv}); pi = {p: i for i, p in enumerate(pids)}
    byc = defaultdict(list)
    for p, x in allv:
        byc[pi[p]].append(x)
    sums = np.array([sum(byc[i]) for i in range(len(pids))]); cnts = np.array([len(byc[i]) for i in range(len(pids))])
    rg = np.random.default_rng(0); bs = []
    for _ in range(NB_SMALL):
        i = rg.integers(0, len(pids), len(pids)); bs.append(sums[i].sum() / cnts[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    OUT["T"][f] = dict(per_model=per_m, pooled=float(sums.sum() / cnts.sum()), ci=(float(lo), float(hi)), n_inst=len(pids))
    print(f"  {f:16s} pooled {sums.sum() / cnts.sum():+.3f} [{lo:+.3f},{hi:+.3f}] n_inst={len(pids)} | "
          + " ".join(f"{m} {x:+.3f}" for m, x in per_m.items() if x is not None))

json.dump(OUT, open(os.path.join(HERE, os.environ.get("OUTNAME", "recompute_merged.json")), "w"), indent=1,
          default=lambda o: o.tolist() if hasattr(o, "tolist") else (float(o) if isinstance(o, np.floating) else str(o)))
print("\nwrote", os.path.join(HERE, os.environ.get("OUTNAME", "recompute_merged.json")))
