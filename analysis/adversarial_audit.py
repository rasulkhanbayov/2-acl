#!/usr/bin/env python3
"""Adversarial experimental audit (prompt 8, 2026-11-28): analyses of EXISTING outputs that test
alternative explanations a skeptical reviewer would raise. CPU only. Run from the repository root:

    python3 analysis/adversarial_audit.py

The loading and scoring code is executed verbatim from recompute_merged.py (everything above its
section N), so every rule (case folding, tau, >=2 parseable answers, B3-B5 statistic) is identical
to the paper's numbers. Writes adversarial_audit.json next to this script.

Checks (internal numbering):
  X1  split-half target: signal from renderings 0-3, label = RM correctness on renderings 4-7, and back
  X2  selective prediction: AURC and accuracy at 50/80% coverage, REA vs B1
  X3  aggregation over rephrasings (B4) and framings (B5) vs RM over renderings, same budget
  X4  temperature confound: per-sample accuracy at T=0.7 vs greedy rendering-0 accuracy
  X5  cross-fitted best-style single rendering vs RM (is RM just picking the easy renderings?)
  X6  held-fixed ablation split by the level held fixed
  X7  instances every model gets wrong with the same answer (residual key errors?)
  X8  dropping the sets that contain a pixel-identical pair
  X9  Holm within the secondary families of tests
  X10 rendering 0 representativeness
"""
import hashlib, json, os, sys
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NB", "2000")
src = open(os.path.join(HERE, "recompute_merged.py")).read()
cut = src.index("# ------------------------------------------------------------------------------ N. counts")
exec(compile(src[:cut], "recompute_merged.py[head]", "exec"))   # defines P, PIX, REAL, ALL, helpers, NB
AUD = {}
rng = np.random.default_rng(7)


def pv(t):
    return t[3] if len(t) > 3 else None


# ----------------------------------------------------------------------------------- X1 split-half
print("\nX1. Split-half target: REA and B1 from one half of the renderings, label = RM correctness on the other half")
AUD["X1"] = {}
H = [(0, 1, 2, 3), (4, 5, 6, 7)]
for m in MODELS:
    rows = []
    for r in P[m]:
        for a, b in [(0, 1), (1, 0)]:
            ia, ib = H[a], H[b]
            ra, _ = agg([r["ans"][i] for i in ia], r["at"])
            _, pb = agg([r["ans"][i] for i in ib], r["at"])
            lps = [r["lps"][i] for i in ia]
            if ra is None or pb is None or any(x is None for x in lps):
                continue
            rows.append(dict(pid=r["pid"], m=m, rea=ra, B1=float(np.mean(lps)), y=correct(pb, r["truth"], r["at"])))
    d = dA(rows, "rea", "B1")
    AUD["X1"][m] = dict(n=len(rows), rea=AU(rows, "rea"), b1=AU(rows, "B1"), d=d)
    print(f"  {MN[m]:14s} rows={len(rows)} REA {AU(rows, 'rea'):.3f} B1 {AU(rows, 'B1'):.3f} REA-B1 {fmt(d)}")
    for x in rows:
        x["m"] = m
    AUD["X1"].setdefault("_rows", []).extend(rows)
allx1 = AUD["X1"].pop("_rows")
AUD["X1"]["mean_models"] = d_models(allx1, "rea", "B1")[0]
print(f"  mean over models REA-B1 {fmt(AUD['X1']['mean_models'])}")


# ----------------------------------------------------------------------------------- X2 selective
def sel_metrics(score, y):
    """AURC (mean risk over coverage, ties handled as blocks) and accuracy at 50/80% coverage."""
    score = np.asarray(score, float); y = np.asarray(y, float); n = len(y)
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order]
    uniq, start = np.unique(-s, return_index=True)
    bounds = list(start) + [n]
    risks, covs = [], []
    cum_n = 0; cum_c = 0.0
    for g in range(len(uniq)):
        a, b = bounds[g], bounds[g + 1]
        k = b - a; mu = yy[a:b].mean()
        for j in range(1, k + 1):                 # expected curve under random tie-breaking
            risks.append(1 - (cum_c + j * mu) / (cum_n + j))
        cum_n += k; cum_c += yy[a:b].sum()
    risks = np.array(risks)
    acc_at = {}
    for c in (0.5, 0.8):
        k = int(np.ceil(c * n)); acc_at[c] = 1 - risks[k - 1]
    return float(risks.mean()), acc_at


print("\nX2. Selective prediction (answer with RM, abstain on low score): AURC (lower is better), accuracy at coverage")
AUD["X2"] = {}
for m in MODELS:
    rr = [r for r in P[m] if r["B1"] is not None]
    y = np.array([r["y"] for r in rr]); a = np.array([r["rea"] for r in rr]); b = np.array([r["B1"] for r in rr])
    ma, aa = sel_metrics(a, y); mb, ab = sel_metrics(b, y)
    cl = np.array([r["pid"] for r in rr]); bs = []
    for _ in range(NB):
        i = rng.integers(0, len(y), len(y))
        bs.append([sel_metrics(a[i], y[i])[0] - sel_metrics(b[i], y[i])[0],
                   sel_metrics(a[i], y[i])[1][0.8] - sel_metrics(b[i], y[i])[1][0.8]])
    bs = np.array(bs)
    d_aurc = (ma - mb, *np.percentile(bs[:, 0], [2.5, 97.5]))
    d_80 = (aa[0.8] - ab[0.8], *np.percentile(bs[:, 1], [2.5, 97.5]))
    AUD["X2"][m] = dict(aurc_rea=ma, aurc_b1=mb, d_aurc=d_aurc, acc80_rea=aa[0.8], acc80_b1=ab[0.8], d_acc80=d_80,
                        acc50_rea=aa[0.5], acc50_b1=ab[0.5], full_acc=float(y.mean()))
    print(f"  {MN[m]:14s} AURC REA {ma:.3f} B1 {mb:.3f} diff {fmt(d_aurc)} | acc@80% REA {aa[0.8]:.3f} B1 {ab[0.8]:.3f} "
          f"diff {fmt(d_80)} | acc@50% {aa[0.5]:.3f} vs {ab[0.5]:.3f} | full {y.mean():.3f}")

# ----------------------------------------------------------------------------------- X3 rephrase aggregation
print("\nX3. Same budget, aggregate 8 rephrasings (B4) or 8 framings (B5) of rendering 0 vs RM over 8 renderings")
AUD["X3"] = {}
bls = {}
for m in MODELS:
    for v in VS:
        for l in open(f"results/{v}_{m}{SUF}/baselines_seed0.jsonl"):
            b = json.loads(l); bls[(m, f"{v}:{b['instance_id']}")] = b
for m in MODELS:
    rows = []
    for r in P[m]:
        b = bls.get((m, r["pid"]), {})
        o = dict(pid=r["pid"], y=r["y"])
        for k, key in [("rp", "b4_answers"), ("fr", "b5_answers"), ("sc", "b3_answers")]:
            _, pr = agg(b.get(key) or [], r["at"], kmin=1)
            o[k] = correct(pr, r["truth"], r["at"]) if pr is not None else 0
            vals = [correct(x, r["truth"], r["at"]) for x in (b.get(key) or []) if x not in (None, UNP)]
            o[k + "_each"] = float(np.mean(vals)) if vals else 0.0
        o["y0"] = r["y0"]
        rows.append(o)
    o = dict(rm=float(np.mean([x["y"] for x in rows])), rephrase=float(np.mean([x["rp"] for x in rows])),
             framing=float(np.mean([x["fr"] for x in rows])), d_rp=dM(rows, "y", "rp"), d_fr=dM(rows, "y", "fr"),
             rephrase_each=float(np.mean([x["rp_each"] for x in rows])), framing_each=float(np.mean([x["fr_each"] for x in rows])),
             sample_each=float(np.mean([x["sc_each"] for x in rows])), r0=float(np.mean([x["y0"] for x in rows])),
             d_sample_minus_r0=dM(rows, "sc_each", "y0"))
    AUD["X3"][m] = o
    print(f"  {MN[m]:14s} RM {o['rm']:.3f} | rephrase-mode {o['rephrase']:.3f} (RM minus it {fmt(o['d_rp'])}) | framing-mode "
          f"{o['framing']:.3f} ({fmt(o['d_fr'])}) | per-prompt acc rephrase {o['rephrase_each']:.3f} framing {o['framing_each']:.3f}")
    print(f"  {'':14s} X4 temperature: per-sample acc at T=0.7 {o['sample_each']:.3f} vs greedy rendering-0 {o['r0']:.3f} "
          f"diff {fmt(o['d_sample_minus_r0'])}")

# ----------------------------------------------------------------------------------- X5 best-style single render
print("\nX5. Cross-fitted best-style single rendering (logistic model on style one-hots, fit on 2 instantiations, applied to the 3rd)")
FACT = ["library", "palette", "theme", "gridlines", "aspect_ratio", "font_scale", "dpi", "tick_density", "legend_loc",
        "bar_labels", "bar_orient", "bar_sort", "stack_order", "pie_start_angle", "pie_explode", "line_style", "marker", "axis_zero"]


def feats(r, i, vocab):
    x = np.zeros(len(vocab) + 1); x[-1] = 1.0
    st = r["styles"][i]
    for f in FACT:
        k = (r["fam"], f, json.dumps(st.get(f)))
        if k in vocab:
            x[vocab[k]] = 1.0
    k = ("fam", r["fam"], r["qt"])
    if k in vocab:
        x[vocab[k]] = 1.0
    return x


def fit_logit(X, y, l2=1.0, iters=60):
    w = np.zeros(X.shape[1])
    for _ in range(iters):                                    # Newton / IRLS with ridge
        p = 1 / (1 + np.exp(-X @ w)); W = p * (1 - p)
        H_ = X.T @ (X * W[:, None]) + l2 * np.eye(X.shape[1]); g = X.T @ (p - y) + l2 * w
        w -= np.linalg.solve(H_, g)
    return w


AUD["X5"] = {}
for m in MODELS:
    picks = []
    for test in VS:
        train = [r for r in P[m] if r["ds"] != test]
        vocab = {}
        for r in train:
            vocab.setdefault(("fam", r["fam"], r["qt"]), len(vocab))
            for i in range(len(r["styles"])):
                for f in FACT:
                    vocab.setdefault((r["fam"], f, json.dumps(r["styles"][i].get(f))), len(vocab))
        X, Y = [], []
        for r in train:
            for i, a in enumerate(r["ans"]):
                if a in (None, UNP):
                    continue
                X.append(feats(r, i, vocab)); Y.append(correct(a, r["truth"], r["at"]))
        w = fit_logit(np.array(X), np.array(Y, float))
        for r in P[m]:
            if r["ds"] != test:
                continue
            sc = [feats(r, i, vocab) @ w for i in range(len(r["ans"]))]
            i = int(np.argmax(sc))
            picks.append(dict(pid=r["pid"], best=correct(r["ans"][i], r["truth"], r["at"]), y=r["y"], single=r["single"]))
    o = dict(best=float(np.mean([x["best"] for x in picks])), rm=float(np.mean([x["y"] for x in picks])),
             single=float(np.mean([x["single"] for x in picks])), d_rm_best=dM(picks, "y", "best"),
             d_best_single=dM(picks, "best", "single"))
    AUD["X5"][m] = o
    print(f"  {MN[m]:14s} single {o['single']:.3f} best-style {o['best']:.3f} (minus single {fmt(o['d_best_single'])}) "
          f"RM {o['rm']:.3f} (RM minus best-style {fmt(o['d_rm_best'])})")

# ----------------------------------------------------------------------------------- X6 held-fixed by level
print("\nX6. Held-fixed ablation split by the level held fixed (K=4, own-RM@4 targets, 5 draws)")
AUD["X6"] = {}
for factor, fams in [("bar_labels", {"bar", "log_axis"}), ("library", None)]:
    AUD["X6"][factor] = {}
    for m in MODELS:
        rg = np.random.default_rng(0); recs = defaultdict(lambda: dict(F=[], FA=[], V=[], VA=[]))
        for r in P[m]:
            if fams and r["fam"] not in fams:
                continue
            lv = [str(s.get(factor)) for s in r["styles"]]; levels = sorted(set(lv))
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
                    continue
                d = recs[L0]
                d["F"].append(rf); d["FA"].append(correct(mf, r["truth"], r["at"]))
                d["V"].append(rv); d["VA"].append(correct(mv, r["truth"], r["at"]))
        o = {}
        for L0, d in sorted(recs.items()):
            o[L0] = dict(n=len(d["F"]), auroc_fixed=auroc(d["F"], d["FA"]), auroc_varied=auroc(d["V"], d["VA"]),
                         acc_fixed=float(np.mean(d["FA"])), acc_varied=float(np.mean(d["VA"])),
                         unanimous_fixed=float(np.mean(np.array(d["F"]) == 1)), unanimous_varied=float(np.mean(np.array(d["V"]) == 1)))
        AUD["X6"][factor][m] = o
        print(f"  {factor:10s} {MN[m]:14s} " + " | ".join(
            f"fixed={L0} n={x['n']} AUROC fixed {x['auroc_fixed']:.3f} varied {x['auroc_varied']:.3f} "
            f"acc {x['acc_fixed']:.3f}/{x['acc_varied']:.3f} unanimous {x['unanimous_fixed']:.2f}/{x['unanimous_varied']:.2f}"
            for L0, x in o.items()))

# ----------------------------------------------------------------------------------- X7 consensus-wrong
print("\nX7. Instances that every model answers wrongly, with the same aggregated answer")
by = defaultdict(dict)
for m in MODELS:
    for r in P[m]:
        by[r["pid"]][m] = r
cw = []
for pid, d in by.items():
    if len(d) < len(MODELS) or any(d[m]["y"] for m in MODELS):
        continue
    preds = [d[m]["pred"] for m in MODELS]; at = d[MODELS[0]]["at"]
    same = all(agree(preds[0], p, at) for p in preds[1:]) if at == "numeric" else len(set(preds)) == 1
    allwrong_unan = all(d[m]["rea"] == 1 for m in MODELS)
    cw.append(dict(pid=pid, fam=d[MODELS[0]]["fam"], qt=d[MODELS[0]]["qt"], at=at, same=same, unanimous=allwrong_unan,
                   pred=preds[0], truth=d[MODELS[0]]["truth"]))
same = [x for x in cw if x["same"]]
AUD["X7"] = dict(all_wrong=len(cw), all_wrong_same=len(same), all_wrong_same_unanimous=sum(x["unanimous"] for x in same),
                 by_family=dict(Counter(x["fam"] + "/" + x["qt"] for x in same)), cases=same)
print(f"  all 4 models wrong: {len(cw)} of {len(by)}; same wrong answer across models: {len(same)} "
      f"(all 32 renderings unanimous: {AUD['X7']['all_wrong_same_unanimous']})")
print("  by family/question:", AUD["X7"]["by_family"])
for x in same[:40]:
    print(f"    {x['pid']:45s} {x['at']:11s} pred={str(x['pred'])[:22]:22s} truth={str(x['truth'])[:22]:22s} unanimous={x['unanimous']}")

# ----------------------------------------------------------------------------------- X8 pixel-identical pairs
print("\nX8. Sets containing a pixel-identical pair of images")
dup = set()
for v in VS:
    for l in open(f"data/rendeq_{v}_merged/manifest.jsonl"):
        mm = json.loads(l)
        hs = [hashlib.md5(open(os.path.join(mm["image_dir"], x["image"]), "rb").read()).hexdigest() for x in mm["renderings"]]
        if len(set(hs)) < len(hs):
            dup.add(f"{v}:{mm['instance_id']}")
AUD["X8"] = dict(n_sets=len(dup))
for m in MODELS:
    keep = [r for r in P[m] if r["pid"] not in dup]
    AUD["X8"][m] = dict(n=len(keep), d=dA(keep, "rea", "B1"), d_all=dA(P[m], "rea", "B1"))
    print(f"  {MN[m]:14s} without {len(dup)} sets: REA-B1 {fmt(AUD['X8'][m]['d'])} (all: {fmt(AUD['X8'][m]['d_all'])})")

# ----------------------------------------------------------------------------------- X9 Holm within families
print("\nX9. Holm within secondary families (alpha 0.05), from recompute_merged.json")
R = json.load(open(os.path.join(HERE, "recompute_merged.json")))


def holm(tests):
    tests = sorted(tests, key=lambda t: t[1]); out = []; stop = False
    for i, (name, p, d) in enumerate(tests):
        ok = (not stop) and p is not None and p <= 0.05 / (len(tests) - i); stop = stop or not ok
        out.append(dict(test=name, p=p, d=d, reject=ok))
    return out


fam_tests = {
    "answer_type": [(f"{m}:{at}", R["M"][m][at]["d"][3], R["M"][m][at]["d"]) for m in MODELS for at in ["categorical", "numeric"]],
    "per_family": [(f, R["E"][f]["d"][3], R["E"][f]["d"]) for f in R["E"]],
    "tau": [(f"{m}:{t}", R["I"][m][t]["d"][3], R["I"][m][t]["d"]) for m in MODELS for t in ["0.01", "0.02", "0.05", "0.1"]],
    "concentrated": [(f"{m}:{k}", R["D"][m][k]["b1_minus_rea"][3], R["D"][m][k]["b1_minus_rea"]) for m in MODELS for k in ["conc", "diff"] if k in R["D"][m]],
    "rm_vs_pixel": [(f"{m}:{k}", R["J"][m][k][3], R["J"][m][k]) for m in R["J"] for k in ["d_common", "d_acc"]],
}
AUD["X9"] = {}
for fam, tests in fam_tests.items():
    res = holm(tests); AUD["X9"][fam] = res
    raw = sum((d[1] > 0 or d[2] < 0) for _, _, d in tests)
    print(f"  {fam:12s} raw significant {raw}/{len(tests)}, survive Holm {sum(x['reject'] for x in res)}: "
          + ", ".join(f"{x['test']}{'*' if x['reject'] else ''}" for x in res if (x['d'][1] > 0 or x['d'][2] < 0)))

# ----------------------------------------------------------------------------------- X10 rendering 0
AUD["X10"] = {m: dict(r0=float(np.mean([r["y0"] for r in P[m]])), single=float(np.mean([r["single"] for r in P[m]])),
                     d=dM(P[m], "y0", "single")) for m in MODELS}
print("\nX10. Rendering-0 accuracy vs mean single-render accuracy:",
      {m: f"{o['r0']:.3f} vs {o['single']:.3f} {fmt(o['d'])}" for m, o in AUD["X10"].items()})

json.dump(AUD, open(os.path.join(HERE, "adversarial_audit.json"), "w"), indent=1,
          default=lambda o: o.tolist() if hasattr(o, "tolist") else (float(o) if isinstance(o, np.floating) else str(o)))
print("\nwrote adversarial_audit.json")
