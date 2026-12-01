#!/usr/bin/env python3
"""Red-flag m6 (2026-12-01): paired test of value labels against the plotting library in the
held-fixed ablation (Section 6.2 "Which style factor matters", Fig. 2c).

The paper's ablation (recompute_merged.py, section S) scores each factor on its own eligible
instances: 278 bar and log-axis instances for value labels, 968 instances for the library. This
script replays exactly the same random subsets (same seed, same order of random draws), checks
that it reproduces the stored per-factor numbers, and then restricts both factors to the
instances eligible for both. On that common subset it bootstraps

    (AUROC drop from holding labels fixed) - (AUROC drop from holding the library fixed)

over instances, per model and averaged over models (instances resampled jointly across models),
and the same paired difference for RM@4 accuracy. Writes paired_factor_test.json.
DRAWS=20 (default 5) repeats the test with more random subsets per instance, as a sensitivity check;
it cannot reproduce the stored per-factor numbers and writes paired_factor_test_draws20.json.
Run from the repository root:  MODELS="7b 3b internvl m4 q32" NB=5000 python3 analysis/paired_factor_test.py"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
for m in MODELS:
    for r in P[m]:
        r["m"] = m

FACTORS = [("library", None), ("bar_labels", {"bar", "log_axis"})]
DRAWS = int(os.environ.get("DRAWS", 5))   # the paper's ablation uses 5; other values are a sensitivity check
TAG = "" if DRAWS == 5 else f"_draws{DRAWS}"


def draws(m, factor, fams):
    """Replays recompute_merged.py section S for one model and factor.
    Returns {pid: (fixed REA, varied REA, fixed RM@4 correct, varied RM@4 correct)}, 5 draws each."""
    rg = np.random.default_rng(0); out = {}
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
        for _ in range(DRAWS):
            big = [L_ for L_ in levels if len(idx[L_]) >= 4]; L0 = big[rg.integers(len(big))]
            f_idx = rg.choice(idx[L0], 4, replace=False)
            v_idx = np.concatenate([rg.choice(idx[L_], 2, replace=False) for L_ in levels])
            rf, mf = agg([r["ans"][i] for i in f_idx], r["at"]); rv, mv = agg([r["ans"][i] for i in v_idx], r["at"])
            if rf is None or rv is None:
                break
            fx.append(rf); vr.append(rv); fa.append(correct(mf, r["truth"], r["at"])); va.append(correct(mv, r["truth"], r["at"]))
        if len(fx) == DRAWS:
            out[r["pid"]] = (fx, vr, fa, va)
    return out


def drop(T, i):
    """Mean over draws of AUROC(varied) - AUROC(fixed) on rows i; None if a class is missing."""
    F_, V_, FA, VA = T
    vals = []
    for k in range(DRAWS):
        if not (0 < FA[i, k].sum() < len(i) and 0 < VA[i, k].sum() < len(i)):
            return None
        vals.append(auroc(V_[i, k], VA[i, k]) - auroc(F_[i, k], FA[i, k]))
    return float(np.mean(vals))


def arr(D, pids):
    return tuple(np.array([D[p][j] for p in pids], float) for j in range(4))


stored = json.load(open(os.path.join(HERE, "recompute_merged.json")))["S"]
D = {m: {f: draws(m, f, fams) for f, fams in FACTORS} for m in MODELS}
out = {"meta": dict(NB=NB, models=MODELS, draws=DRAWS, seed_draws=0, seed_boot=42), "reproduce": {}, "per_model": {}}

# 1. reproduce the paper's per-factor point estimates on each factor's own instances
ok = True
for m in MODELS:
    for f, _ in FACTORS:
        pids = list(D[m][f]); T = arr(D[m][f], pids); n = len(pids)
        av = float(np.mean([auroc(T[1][:, k], T[3][:, k]) for k in range(DRAWS)]))
        af = float(np.mean([auroc(T[0][:, k], T[2][:, k]) for k in range(DRAWS)]))
        s = stored[f][m]; same = n == s["n"] and abs(av - s["auroc_varied"]) < 1e-12 and abs(af - s["auroc_fixed"]) < 1e-12
        ok &= same
        out["reproduce"][f"{m}:{f}"] = dict(n=n, auroc_varied=av, auroc_fixed=af, matches_stored=bool(same))
        print(f"[reproduce] {m:8s} {f:10s} n={n} varied {av:.4f} fixed {af:.4f} stored n={s['n']} "
              f"{s['auroc_varied']:.4f}/{s['auroc_fixed']:.4f} -> {'OK' if same else 'MISMATCH'}")
if not ok and DRAWS == 5:
    raise SystemExit("the replay does not reproduce recompute_merged.json section S; stopping")

# 2. paired test on the instances eligible for both factors
rg = np.random.default_rng(42)
G = {}
for m in MODELS:
    common = sorted(set(D[m]["library"]) & set(D[m]["bar_labels"]))
    TL, TB = arr(D[m]["bar_labels"], common), arr(D[m]["library"], common)
    G[m] = (common, TL, TB)
cl = sorted(set().union(*[set(G[m][0]) for m in MODELS])); ci = {c: i for i, c in enumerate(cl)}
IDX = {}
for m in MODELS:
    ix = -np.ones(len(cl), int)
    for j, p in enumerate(G[m][0]):
        ix[ci[p]] = j
    IDX[m] = ix


def stats(m, rows):
    _, TL, TB = G[m]
    dl, db = drop(TL, rows), drop(TB, rows)
    al = float(np.mean(TL[3][rows] - TL[2][rows])); ab = float(np.mean(TB[3][rows] - TB[2][rows]))
    return dl, db, al, ab


def ci_(x):
    x = np.array([v for v in x if v is not None]); lo, hi = np.percentile(x, [2.5, 97.5]); f0 = float(np.mean(x <= 0))
    return float(lo), float(hi), float(min(1.0, 2 * min(f0, 1 - f0))), int(len(x))


allc = np.arange(len(cl))
pt = {m: stats(m, IDX[m][IDX[m] >= 0]) for m in MODELS}
bs = {m: [] for m in MODELS}; bmean, bmean4 = [], []
for _ in range(NB):
    pick = rg.integers(0, len(cl), len(cl))
    dd, dd4 = [], []
    for m in MODELS:
        rows = IDX[m][pick]; rows = rows[rows >= 0]
        dl, db, al, ab = stats(m, rows)
        rec = (None if dl is None or db is None else dl - db, dl, db, al - ab)
        bs[m].append(rec)
        if rec[0] is not None:
            dd.append(rec[0])
            if m != "m4":
                dd4.append(rec[0])
    bmean.append(np.mean(dd) if len(dd) == len(MODELS) else None)
    bmean4.append(np.mean(dd4) if len(dd4) == len([x for x in MODELS if x != "m4"]) else None)

print(f"\nPaired labels-minus-library on the common subset (AUROC drop = varied minus fixed), bootstrap {NB}")
for m in MODELS:
    dl, db, al, ab = pt[m]; n = len(G[m][0])
    d = ci_([b[0] for b in bs[m]]); dlc = ci_([b[1] for b in bs[m]]); dbc = ci_([b[2] for b in bs[m]]); da = ci_([b[3] for b in bs[m]])
    out["per_model"][m] = dict(n_common=n, n_labels_own=len(D[m]["bar_labels"]), n_library_own=len(D[m]["library"]),
                               drop_labels=(dl,) + dlc[:3], drop_library=(db,) + dbc[:3],
                               d_auroc=(dl - db,) + d[:3], d_acc=(al - ab,) + da[:3], valid_reps=d[3])
    print(f"  {MN[m]:15s} n={n} labels drop {dl:+.3f} [{dlc[0]:+.3f},{dlc[1]:+.3f}] library drop {db:+.3f} [{dbc[0]:+.3f},{dbc[1]:+.3f}] "
          f"| labels-library {fmt((dl - db,) + d[:3])} p={d[2]:.4f} | RM@4 acc diff {fmt((al - ab,) + da[:3])} (valid reps {d[3]})")
pm = float(np.mean([pt[m][0] - pt[m][1] for m in MODELS])); c = ci_(bmean)
out["mean_models"] = (pm,) + c[:3]
line = f"  MEAN over {len(MODELS)} models: {fmt((pm,) + c[:3])} p={c[2]:.4f} (valid reps {c[3]})"
if "m4" in MODELS:
    pm4 = float(np.mean([pt[m][0] - pt[m][1] for m in MODELS if m != "m4"])); c4 = ci_(bmean4)
    out["mean_models_no_m4"] = (pm4,) + c4[:3]; line += f" | without Gemma {fmt((pm4,) + c4[:3])}"
print(line)
out["holm_per_model"] = []
tests = sorted(((m, out["per_model"][m]["d_auroc"]) for m in MODELS), key=lambda t: t[1][3]); stop = False
for i, (m, d) in enumerate(tests):
    thr = 0.05 / (len(tests) - i); rej = (not stop) and d[3] <= thr; stop = stop or not rej
    out["holm_per_model"].append(dict(m=m, p=d[3], thr=thr, reject=bool(rej)))
print("  Holm over the per-model tests:", [(MN[h['m']], round(h['p'], 4), 'REJECT' if h['reject'] else 'keep') for h in out["holm_per_model"]])
json.dump(out, open(os.path.join(HERE, f"paired_factor_test{TAG}.json"), "w"), indent=1, default=float)
print(f"wrote paired_factor_test{TAG}.json")
