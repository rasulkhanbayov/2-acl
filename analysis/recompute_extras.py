#!/usr/bin/env python3
"""Appendix extras on the merged pools, same rules as recompute_merged.py (case-folded categorical
matching, tau=5% numeric agreement, >=2 parseable renderings). Run from the repository root:
    python3 analysis/recompute_extras.py
Writes recompute_extras.json next to this script."""
import json, os, sys
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
from fig_data import valid, correct, fold, MODELS  # noqa: E402
from rendereq_metrics import rea_categorical, rea_numeric, rm_categorical, rm_numeric  # noqa: E402

VS = ["v4", "v5", "v6"]; EPS = 1e-9; TAU = 0.05
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)


def agree(a, b, at):
    return abs(a - b) / ((abs(a) + abs(b)) / 2 + EPS) <= TAU if at == "numeric" else a == b


rows = []
for m in MODELS:
    for v in VS:
        man = {json.loads(l)["instance_id"]: json.loads(l) for l in open(f"data/rendeq_{v}_merged/manifest.jsonl")}
        g = defaultdict(dict)
        for l in open(f"results/{v}_{m}_merged/seed0.jsonl"):
            r = json.loads(l); g[r["instance_id"]][r["style_idx"]] = r
        for iid, rr in g.items():
            rr = [rr[i] for i in sorted(rr)]
            inst = man[iid]; at = inst["answer"]["answer_type"]; tv = inst["answer"]["value"]
            ans = [r["parsed_answer"] for r in rr]; vals = valid(ans, at)
            if len(vals) < 2:
                continue
            if at == "numeric":
                rea, pred = float(rea_numeric(vals)), float(rm_numeric(vals))
            else:
                rea, pred = float(rea_categorical(vals)), rm_categorical(vals)
            per = [(valid([a], at) or [None])[0] for a in ans]
            rows.append(dict(m=m, pid=f"{v}:{iid}", fam=inst["family"], at=at, rea=rea, z=correct(pred, tv, at),
                             single=float(np.mean([correct(x, tv, at) for x in vals])), vals=vals, per=per,
                             styles=[r["style"] for r in rr], truth=tv))
OUT = {}
# diffuseness by family (wrong-mode categorical)
OUT["L_by_family"] = {}
for fam in sorted({r["fam"] for r in rows}):
    o = {}
    for m in MODELS:
        wm = [r for r in rows if r["m"] == m and r["fam"] == fam and r["at"] == "categorical" and not r["z"]]
        Ls = []
        for r in wm:
            c = Counter(r["vals"]); k = len(r["vals"])
            Ls.append((1 - c.get(fold(r["truth"]), 0) / k) / (c.most_common(1)[0][1] / k))
        o[m] = dict(n=len(wm), share_L1=float(np.mean(np.isclose(Ls, 1.0))) if Ls else None,
                    median=float(np.median(Ls)) if Ls else None)
    OUT["L_by_family"][fam] = o
    print(f"{fam:12s} wrong-mode categorical: " + " ".join(f"{m} n={o[m]['n']} L1={o[m]['share_L1'] if o[m]['share_L1'] is None else round(o[m]['share_L1'], 2)}" for m in MODELS))
# median threshold 1/L per model
OUT["thr"] = {}
for m in MODELS:
    Ls = []
    for r in rows:
        if r["m"] == m and r["at"] == "categorical" and not r["z"]:
            c = Counter(r["vals"]); k = len(r["vals"])
            Ls.append((1 - c.get(fold(r["truth"]), 0) / k) / (c.most_common(1)[0][1] / k))
    OUT["thr"][m] = dict(n=len(Ls), median_L=float(np.median(Ls)), median_thr=float(np.median(1 / np.array(Ls))),
                         share_L1=float(np.mean(np.isclose(Ls, 1.0))))
print("thresholds:", OUT["thr"])
# RFR by family and RFR-accuracy correlation across families
fr = {}
for fam in sorted({r["fam"] for r in rows}):
    rr = [r for r in rows if r["fam"] == fam]
    fr[fam] = dict(rfr=float(np.mean([r["rea"] < 1 for r in rr])), acc=float(np.mean([r["single"] for r in rr])))
cor = float(np.corrcoef([fr[f]["rfr"] for f in fr], [fr[f]["acc"] for f in fr])[0, 1])
OUT["rfr_family"] = fr; OUT["rfr_acc_r"] = cor
OUT["rer"] = {m: float(np.mean([r["single"] for r in rows if r["m"] == m])) for m in MODELS}
print("RFR by family:", {f: round(x["rfr"], 2) for f, x in fr.items()}, "r(RFR, acc) =", round(cor, 2))
# cross- and within-level disagreement rates for the top factors (applicable families)
APP = {"library": None, "bar_labels": {"bar", "log_axis"}, "bar_orient": {"bar", "log_axis", "grouped_bar", "stacked_bar"}}
OUT["rates"] = {}
for f, fams in APP.items():
    cr, wr, pids = [], [], []
    for r in rows:
        if fams and r["fam"] not in fams:
            continue
        lv = [json.dumps(s.get(f)) for s in r["styles"]]
        if len(set(lv)) < 2:
            continue
        c = [0, 0]; w = [0, 0]
        for i, j in combinations(range(len(lv)), 2):
            if r["per"][i] is None or r["per"][j] is None:
                continue
            d = int(not agree(r["per"][i], r["per"][j], r["at"]))
            if lv[i] != lv[j]:
                c[0] += d; c[1] += 1
            else:
                w[0] += d; w[1] += 1
        if c[1] and w[1]:
            cr.append(c[0] / c[1]); wr.append(w[0] / w[1]); pids.append(r["pid"])
    cr, wr = np.array(cr), np.array(wr)
    up = sorted(set(pids)); idx = defaultdict(list)
    for i, p in enumerate(pids):
        idx[p].append(i)
    bc, bw = [], []
    for _ in range(2000):
        sel = np.concatenate([idx[up[k]] for k in rng.integers(0, len(up), len(up))])
        bc.append(cr[sel].mean()); bw.append(wr[sel].mean())
    OUT["rates"][f] = dict(n=len(cr), cross=float(cr.mean()), cross_ci=[float(x) for x in np.percentile(bc, [2.5, 97.5])],
                           within=float(wr.mean()), within_ci=[float(x) for x in np.percentile(bw, [2.5, 97.5])])
    print(f"{f:10s} n={len(cr)} cross {cr.mean():.3f} {np.percentile(bc, [2.5, 97.5]).round(3)} within {wr.mean():.3f} {np.percentile(bw, [2.5, 97.5]).round(3)}")
json.dump(OUT, open(os.path.join(HERE, "recompute_extras.json"), "w"), indent=1)
