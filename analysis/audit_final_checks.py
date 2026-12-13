"""Final checks of the paper (2026-12-13). CPU only, no inference.

Runs the recompute_merged.py head verbatim (same pools, answers and agree() rule), then
L  Style-factor lifts restricted to the families value labels act on (bar, log-axis), so the
   labels-versus-library comparison uses the same instances. Same estimator as section T
   (cross-level minus within-level pairwise disagreement per instance-model row, cluster
   bootstrap over instances, seed 0). Also the paired difference labels-minus-factor on rows
   where both lifts are defined.
E3b A better-behaved compute-matched comparator for the leave-one-out test of App. K.
Run with MODELS="7b 3b internvl m4 q32" (the head defaults to four models).
Writes audit_final_checks.json next to this script (OUT_JSON overrides).
Run from the repository root (render-equivalence/ in the working tree), like recompute_merged.py."""
import os, json
from itertools import combinations
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NB", "2000")
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
NBX = int(os.environ.get("NB", 2000))
RES = {}


def row_lift(r, f):
    lv = [json.dumps(s.get(f)) for s in r["styles"]]
    if len(set(lv)) < 2:
        return None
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
        return c[0] / c[1] - w[0] / w[1]
    return None


def cluster_mean_ci(pairs, seed=0):
    """pairs = [(pid, value)]; ratio-of-sums cluster bootstrap over pids, as in section T."""
    pids = sorted({p for p, _ in pairs}); pi = {p: i for i, p in enumerate(pids)}
    byc = defaultdict(list)
    for p, x in pairs:
        byc[pi[p]].append(x)
    sums = np.array([sum(byc[i]) for i in range(len(pids))]); cnts = np.array([len(byc[i]) for i in range(len(pids))])
    rg = np.random.default_rng(seed); bs = []
    for _ in range(NBX):
        i = rg.integers(0, len(pids), len(pids)); bs.append(sums[i].sum() / cnts[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(sums.sum() / cnts.sum()), (float(lo), float(hi)), len(pids), int(cnts.sum())


SCOPE = {"bar", "log_axis"}
FACTORS = ["bar_labels", "library", "bar_orient", "dpi", "bar_sort", "theme", "aspect_ratio"]
print("\nL. Lifts within bar and log-axis only (the families value labels act on)")
rows = {f: [] for f in FACTORS}          # (pid, lift)
keyed = {f: {} for f in FACTORS}         # (m, pid) -> lift
for m in MODELS:
    for r in P[m]:
        if r["fam"] not in SCOPE:
            continue
        for f in FACTORS:
            x = row_lift(r, f)
            if x is not None:
                rows[f].append((r["pid"], x)); keyed[f][(m, r["pid"])] = x
RES["L"] = {"scope": sorted(SCOPE), "lifts": {}, "paired_labels_minus": {}}
for f in FACTORS:
    pt, ci, ni, nr = cluster_mean_ci(rows[f])
    RES["L"]["lifts"][f] = dict(lift=pt, ci=ci, n_inst=ni, n_rows=nr)
    print(f"  {f:13s} lift {pt:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]  instances {ni}  rows {nr}")
for f in FACTORS[1:]:
    common = sorted(set(keyed["bar_labels"]) & set(keyed[f]))
    pairs = [(pid, keyed["bar_labels"][(m, pid)] - keyed[f][(m, pid)]) for m, pid in common]
    pt, ci, ni, nr = cluster_mean_ci(pairs)
    RES["L"]["paired_labels_minus"][f] = dict(diff=pt, ci=ci, n_inst=ni, n_rows=nr)
    print(f"  labels minus {f:13s} {pt:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]  rows {nr}")

# ---- E3b: a better-behaved compute-matched comparator for the leave-one-out test ---------------
# audit_open_items.py E3 fit a z-scored logistic combination of rendering i's own token log-prob
# and the mean of the other seven. On Gemma-3-12B and 32B it ranks below its own input, so here:
# (a) z(own)+z(others) with equal weights, (b) the in-sample best weight on rank-transformed inputs
# (optimistic upper bound), (c) 5-fold CV over instances choosing that weight on the training folds.
from rendereq_metrics import auroc as _au
print("\nE3b. Leave-one-out support vs combinations of own and other-seven token log-probability")
RES["E3b"] = {}
W = np.round(np.linspace(0, 1, 21), 2)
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
            L.append((r["pid"], sup, r["lps"][i],
                      float(np.mean([r["lps"][j] for j in range(len(r["lps"])) if j != i])),
                      float(correct(a, r["truth"], r["at"]))))
    pid = np.array([x[0] for x in L]); sup = np.array([x[1] for x in L]); own = np.array([x[2] for x in L])
    oth = np.array([x[3] for x in L]); y = np.array([x[4] for x in L])
    rk = lambda v: (np.argsort(np.argsort(v)) + 0.5) / len(v)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    a_sup, a_own, a_oth = _au(sup, y), _au(own, y), _au(oth, y)
    a_zsum = _au(z(own) + z(oth), y)
    ro, rt = rk(own), rk(oth)
    ins = {float(w): _au(w * ro + (1 - w) * rt, y) for w in W}
    w_best = max(ins, key=ins.get)
    # CV: choose w on training folds (instances), apply on held-out fold, pool held-out scores
    up = np.unique(pid); rg = np.random.default_rng(42); rg.shuffle(up); folds = np.array_split(up, 5)
    sc = np.zeros(len(y))
    for fo in folds:
        te = np.isin(pid, fo); tr = ~te
        # ranks within the training rows, test rows mapped by searchsorted on training values
        so, st = np.sort(own[tr]), np.sort(oth[tr])
        r_o = lambda v: (np.searchsorted(so, v, side="right")) / len(so)
        r_t = lambda v: (np.searchsorted(st, v, side="right")) / len(st)
        wt = max(W, key=lambda w: _au(w * r_o(own[tr]) + (1 - w) * r_t(oth[tr]), y[tr]))
        sc[te] = wt * r_o(own[te]) + (1 - wt) * r_t(oth[te])
    a_cv = _au(sc, y)
    # paired cluster bootstrap over instances of support minus the CV score (CV scores held fixed)
    ui, inv = np.unique(pid, return_inverse=True); idx = [np.where(inv == k)[0] for k in range(len(ui))]
    rb = np.random.default_rng(42); ds = []
    for _ in range(NBX):
        take = np.concatenate([idx[k] for k in rb.integers(0, len(ui), len(ui))])
        if y[take].min() == y[take].max():
            continue
        ds.append(_au(sup[take], y[take]) - _au(sc[take], y[take]))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    RES["E3b"][m] = dict(n=len(y), support=a_sup, own=a_own, others=a_oth, zsum=a_zsum,
                         insample_best=ins[w_best], w_best=w_best, cv_rank=a_cv,
                         d_support_cv=[a_sup - a_cv, float(lo), float(hi)])
    print(f"  {MN[m]:15s} n={len(y)} support {a_sup:.3f} | own {a_own:.3f} others {a_oth:.3f} | z-sum {a_zsum:.3f} | "
          f"in-sample best {ins[w_best]:.3f} (w_own={w_best}) | CV {a_cv:.3f} | support minus CV {a_sup - a_cv:+.3f} [{lo:+.3f},{hi:+.3f}]")

# ---- LA: results without the line questions whose wording admits another answer --------------
# audit_line_ambiguity.py flags line comparison/extremum instances whose answer changes under the
# most-points, largest-point or last-point reading ("any") and, more strictly, every one with
# crossing series ("crossing"). Recompute Table 3's REA-B1, the concentrated share and the
# concentrated-error B1-REA with them removed.
from collections import Counter


def lhat(r):                                     # verbatim from recompute_merged.py section D
    v = valid(r["ans"], "categorical")
    c = Counter(v); k = len(v)
    beta = c.most_common(1)[0][1] / k
    return (1 - c.get(fold(r["truth"]), 0) / k) / beta


LAJ = json.load(open(os.path.join(HERE, "audit_line_ambiguity.json")))["instances"]
EXCL = {"any": {p for p, v in LAJ.items() if v["any_differs"]},
        "crossing": {p for p, v in LAJ.items() if v["crossing"] or v["any_differs"]}}
print(f"\nLA. Without ambiguous line questions ({ {k: len(v) for k, v in EXCL.items()} } instances)")
RES["LA"] = {}
for name, ex in EXCL.items():
    o = {"n_excluded": len(ex)}
    for m in MODELS:
        rows = [r for r in P[m] if r["pid"] not in ex]
        d = dA(rows, "rea", "B1", nb=NBX)
        cat = [r for r in rows if r["at"] == "categorical"]
        wm = [r for r in cat if r["y"] == 0 and r["B1"] is not None]   # as section D
        conc = [r for r in wm if np.isclose(lhat(r), 1.0)]
        pos = [r for r in cat if r["y"] == 1 and r["B1"] is not None]
        cn = [r for r in conc if r["B1"] is not None]
        dc = dA(pos + cn, "B1", "rea", nb=NBX) if cn else None
        o[m] = dict(rea_minus_b1=d, share_L1=len(conc) / len(wm), n_wm=len(wm), conc_b1_minus_rea=dc)
        print(f"  [{name}] {MN[m]:15s} REA-B1 {fmt(d)} | concentrated share {len(conc) / len(wm):.3f} of {len(wm)} "
              f"| conc B1-REA {fmt(dc)}")
    allr = [r for m in MODELS for r in P[m] if r["pid"] not in ex and r["B1"] is not None]
    o["mean_rea_minus_b1"] = d_models(allr, "rea", "B1", nb=NBX)[0]
    print(f"  [{name}] mean over models REA-B1 {fmt(o['mean_rea_minus_b1'])}")
    RES["LA"][name] = o

RES["meta"] = dict(NB=NBX, seed=0, models=MODELS,
                   note="L: section T estimator restricted to bar and log-axis. E3b: leave-one-out comparators.")
out = os.environ.get("OUT_JSON", os.path.join(HERE, "audit_final_checks.json"))
json.dump(RES, open(out, "w"), indent=1)
print("wrote", out)
