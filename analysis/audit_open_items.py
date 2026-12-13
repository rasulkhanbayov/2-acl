#!/usr/bin/env python3
"""Open items from a final internal review of the paper (2026-12-08). CPU only, no inference.
Run from the repository root:
    MODELS="7b 3b internvl m4 q32" NB=2000 python3 analysis/audit_open_items.py

E1  Split-half detection test for re-rendering versus resampling. Agreement over renderings 0-3 and
    agreement over four SC samples of rendering 0 (samples 0-3, and 4-7 as a second draw), both scored
    against the correctness of the aggregated answer of renderings 4-7, which shares no answer with
    either signal. Both signals use four model calls on half A. T=0.7 (the main B3 samples) and T=1.0
    (results/rv_{v}_{m}.jsonl). Semantic entropy over the same four samples, and B1 over renderings
    0-3 for reference. One row per instance (direction A->B only: B3's samples come from rendering 0,
    which lies in half A).
E3  Compute-matched comparators for the leave-one-out test of App. K. Support (rendering i's answer
    against the other seven, eight calls in all) against (a) rendering i's own token log-probability
    (one call, as in the paper), (b) the mean token log-probability over all eight renderings (eight
    calls, the B1 of Table 3), and (c) a 5-fold cross-validated logistic combination of the own and the
    other-seven mean log-probability (eight calls).
E4  The REA+B1 combination of App. G with a bootstrap that refits the same 5-fold estimator as the
    point estimate (2000 replicates), at K=8 and in the split-half setting (both directions, as in
    audit_second_pass.py Y3). Slow: run one process per model, e.g.
    PARTS=E4 MODELS=7b OUT_JSON=analysis/audit_open_items_E4_7b.json, then merge (see the README).
E5  Replays recompute_merged.py section S exactly (same draws and bootstrap stream, 5000 replicates; the
    CIs are checked against recompute_merged.json) to get two-sided bootstrap p-values for the ten
    per-model held-fixed tests of Fig. 1c, then Holm over those ten and the pooled paired
    labels-minus-library test (paired_factor_test.json). Also the labels drop split by which level
    the fixed arm holds.
X   InternVL2-8B single-render accuracy by aspect ratio; concentrated share by question type.
Writes audit_open_items.json next to this script (OUT_JSON overrides). PARTS selects sections."""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NB", "2000")
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
NBX = int(os.environ.get("NB", 2000))
PARTS = os.environ.get("PARTS", "E1 E3 E4 E5 X").split()
RES = {"meta": dict(NB=NBX, models=MODELS, parts=PARTS)}

# ---- attach B3 samples (T=0.7 from the baselines files, T=1.0 from the review run) --------------------
for m in MODELS:
    b07, b10 = {}, {}
    for v in VS:
        p = f"results/{v}_{m}{SUF}/baselines_seed0.jsonl"
        if os.path.exists(p):
            for x in jl(p):
                b07[f"{v}:{x['instance_id']}"] = x.get("b3_answers") or []
        p = f"results/rv_{v}_{m}.jsonl"
        if os.path.exists(p):
            for x in jl(p):
                b10[f"{v}:{x['instance_id']}"] = x.get("b3t10_answers") or []
    for r in P[m]:
        r["m"] = m; r["b07"] = b07.get(r["pid"], []); r["b10"] = b10.get(r["pid"], [])


def d_mean(rows, a, b, yk, models):
    sub = [r for r in rows if r["m"] in models]
    return d_models(sub, a, b, yk, nb=NBX)[0] if len({r["m"] for r in sub}) == len(models) else None


# ---- E1 -------------------------------------------------------------------------------------------
if "E1" in PARTS:
    print(f"\nE1. Split-half: REA on renderings 0-3 vs B3 on four SC samples of rendering 0; label RM of renderings 4-7 ({NBX} resamples)")
    RES["E1"] = {}
    E1rows = []
    for m in MODELS:
        rows = []
        for r in P[m]:
            ra, _ = agg(r["ans"][:4], r["at"]); _, pb = agg(r["ans"][4:], r["at"])
            if ra is None or pb is None:
                continue
            row = dict(pid=r["pid"], m=m, rea=ra, yout=correct(pb, r["truth"], r["at"]))
            lps = r["lps"][:4]
            row["B1h"] = None if any(x is None for x in lps) else float(np.mean(lps))
            for tag, s in [("07", r["b07"]), ("10", r["b10"])]:
                if len(s) == 8:
                    row[f"B3a{tag}"] = agg(s[:4], r["at"])[0]; row[f"B3b{tag}"] = agg(s[4:], r["at"])[0]
                    row[f"B3f{tag}"] = agg(s, r["at"])[0]
                    row[f"SEa{tag}"] = negH(s[:4], r["at"])
            rows.append(row)
        o = dict(n=len(rows), acc_out=float(np.mean([x["yout"] for x in rows])), rea=AU(rows, "rea", "yout"))
        for k in ["B3a07", "B3b07", "B3f07", "SEa07", "B3a10", "B3b10", "SEa10", "B1h"]:
            if sum(x.get(k) is not None for x in rows) > 0.9 * len(rows):
                o[k] = dict(auroc=AU(rows, k, "yout"), d=dA(rows, "rea", k, "yout", nb=NBX), n=sum(x.get(k) is not None for x in rows))
        RES["E1"][m] = o; E1rows += rows
        print(f"  {MN[m]:15s} n={o['n']}  REA(0-3) {o['rea']:.3f} | " + " | ".join(
            f"{k} {o[k]['auroc']:.3f} REA-{k} {fmt(o[k]['d'])}" for k in ["B3a07", "B3b07", "B3a10", "SEa07", "B1h"] if k in o))
    for k in ["B3a07", "B3b07", "B3f07", "SEa07", "B3a10", "B3b10", "SEa10", "B1h"]:
        ms = [m for m in MODELS if k in RES["E1"][m]]
        if len(ms) < 2:
            continue
        d_all = d_mean(E1rows, "rea", k, "yout", ms)
        d_nog = d_mean(E1rows, "rea", k, "yout", [m for m in ms if m != "m4"])
        RES["E1"]["mean_" + k] = dict(all=d_all, no_m4=d_nog, models=ms)
        print(f"  MEAN REA-{k}: {fmt(d_all)} over {len(ms)} models | without Gemma {fmt(d_nog)}")

# ---- E3 -------------------------------------------------------------------------------------------
if "E3" in PARTS:
    print(f"\nE3. Leave-one-out: support vs compute-matched token log-probability ({NBX} resamples)")
    RES["E3"] = {}
    for m in MODELS:
        L = []
        for r in P[m]:
            if any(x is None for x in r["lps"]):
                continue
            v_idx = [(i, a) for i, a in enumerate(r["ans"]) if a not in (None, UNP)]
            for i, a in v_idx:
                vi = valid([a], r["at"])
                if not vi:
                    continue
                oth = valid([x for j, x in v_idx if j != i], r["at"])
                if len(oth) < 2:
                    continue
                sup = float(np.mean([agree(vi[0], z, r["at"]) for z in oth]))
                own = r["lps"][i]; others = float(np.mean([r["lps"][j] for j in range(len(r["lps"])) if j != i]))
                L.append(dict(pid=r["pid"], sup=sup, own=own, all8=float(np.mean(r["lps"])), oth=others,
                              y=correct(a, r["truth"], r["at"])))
        pid = np.array([x["pid"] for x in L]); y = np.array([x["y"] for x in L], float)
        comb, _ = C.cv_auroc(np.array([x["own"] for x in L]), np.array([x["oth"] for x in L]), y, pid)
        o = dict(n=len(L), support=AU(L, "sup"), own=AU(L, "own"), all8=AU(L, "all8"), comb_own_oth=float(comb),
                 d_own=dA(L, "sup", "own", nb=NBX), d_all8=dA(L, "sup", "all8", nb=NBX))
        RES["E3"][m] = o
        print(f"  {MN[m]:15s} n={o['n']} support {o['support']:.3f} | own lp {o['own']:.3f} {fmt(o['d_own'])} | "
              f"mean lp of 8 {o['all8']:.3f} {fmt(o['d_all8'])} | CV own+others {o['comb_own_oth']:.3f} (diff {o['support'] - o['comb_own_oth']:+.3f})")

# ---- E4 -------------------------------------------------------------------------------------------
if "E4" in PARTS:
    print(f"\nE4. REA+B1 combination, bootstrap refitting the same 5-fold estimator ({NBX} replicates)")
    RES["E4"] = {}


    def comb_gain(rea, b1, y, cl, nb):
        pt = C.cv_auroc(rea, b1, y, cl, n_folds=5)[0] - auroc(b1, y)
        rng = np.random.default_rng(42); uniq = np.unique(cl); byc = {u: np.where(cl == u)[0] for u in uniq}; g = []
        for _ in range(nb):
            idx = np.concatenate([byc[u] for u in rng.choice(uniq, len(uniq), replace=True)])
            if len(set(y[idx])) < 2:
                continue
            g.append(C.cv_auroc(rea[idx], b1[idx], y[idx], cl[idx], n_folds=5, seed=int(rng.integers(0, 1_000_000)))[0] - auroc(b1[idx], y[idx]))
        g = np.array(g); lo, hi = np.percentile(g, [2.5, 97.5]); f0 = float(np.mean(g <= 0))
        return (float(pt), float(lo), float(hi), float(min(1.0, 2 * min(f0, 1 - f0))))


    for m in MODELS:
        rr = [r for r in P[m] if r["B1"] is not None]
        full = comb_gain(np.array([r["rea"] for r in rr]), np.array([r["B1"] for r in rr]),
                         np.array([float(r["y"]) for r in rr]), np.array([r["pid"] for r in rr]), NBX)
        S = []; H_ = [(0, 1, 2, 3), (4, 5, 6, 7)]
        for r in P[m]:
            for a_, b_ in [(0, 1), (1, 0)]:
                ra, pa = agg([r["ans"][i] for i in H_[a_]], r["at"]); _, pb = agg([r["ans"][i] for i in H_[b_]], r["at"])
                lps = [r["lps"][i] for i in H_[a_]]
                if ra is None or pb is None or any(x is None for x in lps):
                    continue
                S.append((r["pid"], ra, float(np.mean(lps)), correct(pa, r["truth"], r["at"]), correct(pb, r["truth"], r["at"])))
        cl = np.array([s[0] for s in S]); ra = np.array([s[1] for s in S]); b1 = np.array([s[2] for s in S])
        same = comb_gain(ra, b1, np.array([s[3] for s in S], float), cl, NBX)
        out_ = comb_gain(ra, b1, np.array([s[4] for s in S], float), cl, NBX)
        RES["E4"][m] = dict(full=full, half_same=same, half_out=out_)
        print(f"  {MN[m]:15s} K=8 {fmt(full)} | split-half, same-half label {fmt(same)} | unseen-half label {fmt(out_)}")

# ---- E5 -------------------------------------------------------------------------------------------
if "E5" in PARTS:
    print("\nE5. Labels versus library: Holm over the pooled tests, and the labels drop by fixed level")
    pf = json.load(open(os.path.join(HERE, "paired_factor_test.json")))
    RM_ = json.load(open(os.path.join(HERE, "recompute_merged.json")))
    RES["E5"] = dict(paired_mean=pf.get("mean_models"), paired_mean_no_m4=pf.get("mean_models_no_m4"))
    # family: the ten per-model held-fixed tests of Fig. 1c, replicated exactly from recompute_merged
    # section S (same draws, same bootstrap stream) so the CIs can be checked against the stored ones,
    # plus a two-sided bootstrap p-value; then the pooled paired labels-minus-library test.
    NBS = int(RM_["meta"]["NB"]) if "meta" in RM_ and "NB" in RM_["meta"] else 5000
    pooled = []; RES["E5"]["S_replica"] = {}
    for factor, fams in [("library", None), ("bar_labels", {"bar", "log_axis"})]:
        for m in MODELS:
            rg = np.random.default_rng(0); rows = []
            for r in P[m]:
                if fams and r["fam"] not in fams:
                    continue
                lv = [str(s_.get(factor)) for s_ in r["styles"]]; levels = sorted(set(lv))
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
            for _ in range(NBS):
                i = rg.integers(0, n, n)
                if all(0 < VA[i, k].sum() < n and 0 < FA[i, k].sum() < n for k in range(5)):
                    bs.append(stat(i))
            bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5])
            pv = float(min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))))
            stored = RM_["S"][factor][m]["d_auroc"]
            match = bool(np.allclose([pt, lo, hi], stored, atol=1e-9))
            RES["E5"]["S_replica"][f"{factor} {m}"] = dict(d=(float(pt), float(lo), float(hi)), p=pv, stored=stored, match=match, n=n)
            pooled.append((f"{factor} {m}", pv, (float(pt), float(lo), float(hi))))
            print(f"  replica {factor:10s} {MN[m]:14s} n={n} {fmt((pt, lo, hi))} p={pv:.4f} matches stored: {match}")
    pooled.append(("labels minus library", pf["mean_models"][3], pf["mean_models"]))
    pooled.sort(key=lambda t: t[1]); stop = False; H = []
    for i, (name, p, d) in enumerate(pooled):
        thr = 0.05 / (len(pooled) - i); rej = (not stop) and p <= thr; stop = stop or not rej
        H.append(dict(test=name, p=p, d=d, thr=thr, reject=bool(rej)))
        print(f"  {name:28s} {fmt(d)} p={p:.4f} thr={thr:.4f} {'REJECT' if rej else 'keep'}")
    RES["E5"]["holm"] = H
    # labels drop by the level the fixed arm holds (replays section S's draws for bar_labels)
    byL = {}
    for m in MODELS:
        rg = np.random.default_rng(0); acc = {"True": [[], [], [], []], "False": [[], [], [], []]}
        for r in P[m]:
            if r["fam"] not in {"bar", "log_axis"}:
                continue
            lv = [str(s.get("bar_labels")) for s in r["styles"]]; levels = sorted(set(lv))
            if len(levels) != 2:
                continue
            idx = {L_: [i for i, x in enumerate(lv) if x == L_] for L_ in levels}
            if min(len(x) for x in idx.values()) < 2 or max(len(x) for x in idx.values()) < 4:
                continue
            for _ in range(5):
                big = [L_ for L_ in levels if len(idx[L_]) >= 4]; L0 = big[rg.integers(len(big))]
                f_idx = rg.choice(idx[L0], 4, replace=False)
                v_idx = np.concatenate([rg.choice(idx[L_], 2, replace=False) for L_ in levels])
                rf, mf = agg([r["ans"][i] for i in f_idx], r["at"]); rv, mv = agg([r["ans"][i] for i in v_idx], r["at"])
                if rf is None or rv is None:
                    break
                a = acc[L0]
                a[0].append(rf); a[1].append(correct(mf, r["truth"], r["at"])); a[2].append(rv); a[3].append(correct(mv, r["truth"], r["at"]))
        o = {}
        for L0, a in acc.items():
            if len(a[0]) > 20 and 0 < sum(a[1]) < len(a[1]) and 0 < sum(a[3]) < len(a[3]):
                o[L0] = dict(n_draws=len(a[0]), fixed_auroc=auroc(a[0], a[1]), varied_auroc=auroc(a[2], a[3]),
                             fixed_acc=float(np.mean(a[1])), varied_acc=float(np.mean(a[3])))
                o[L0]["drop"] = o[L0]["varied_auroc"] - o[L0]["fixed_auroc"]
        byL[m] = o
        print(f"  {MN[m]:15s} " + " | ".join(f"fixed labels={L0}: n={x['n_draws']} drop {x['drop']:+.3f} "
                                              f"(fixed acc {x['fixed_acc']:.2f}, varied acc {x['varied_acc']:.2f})" for L0, x in o.items()))
    RES["E5"]["by_fixed_level"] = byL

# ---- X: InternVL by aspect ratio; concentrated share by question type -----------------------------
if "X" in PARTS:
    print("\nX1. Single-render accuracy by aspect ratio (every model, for comparison)")
    RES["X1"] = {}
    for m in MODELS:
        g = defaultdict(list)
        for r in P[m]:
            for i, (a, s) in enumerate(zip(r["ans"], r["styles"])):
                if a in (None, UNP):
                    continue
                g[str(tuple(s.get("aspect_ratio")))].append(correct(a, r["truth"], r["at"]))
        RES["X1"][m] = {k: dict(n=len(v), acc=float(np.mean(v))) for k, v in sorted(g.items())}
        print(f"  {MN[m]:15s} " + "  ".join(f"{k} {x['acc']:.3f} (n={x['n']})" for k, x in RES["X1"][m].items()))

    print("\nX2. Concentrated share (L-hat=1) of wrong-mode categorical instances by question type")
    RES["X2"] = {}
    for m in MODELS:
        o = {}
        for qt in sorted({r["qt"] for r in P[m] if r["at"] == "categorical"}):
            wm = [r for r in P[m] if r["at"] == "categorical" and r["qt"] == qt and r["y"] == 0 and r["B1"] is not None]
            if not wm:
                continue
            L1 = []
            for r in wm:
                v = valid(r["ans"], "categorical"); c = Counter(v); k = len(v)
                L1.append(np.isclose((1 - c.get(fold(r["truth"]), 0) / k) / (c.most_common(1)[0][1] / k), 1.0))
            o[qt] = dict(n_wrong_mode=len(wm), n_conc=int(sum(L1)), share=float(np.mean(L1)))
        RES["X2"][m] = o
        print(f"  {MN[m]:15s} " + "  ".join(f"{qt} {x['n_conc']}/{x['n_wrong_mode']}" for qt, x in o.items()))

OUTJ = os.environ.get("OUT_JSON", os.path.join(HERE, "audit_open_items.json"))
json.dump(RES, open(OUTJ, "w"), indent=1, default=float)
print("\nwrote", OUTJ)
