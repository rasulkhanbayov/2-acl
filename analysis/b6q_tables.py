#!/usr/bin/env python3
"""Corrected P(True) (question shown; audit A3/R27) as the paper's B6, plus counts the text needs.
Run from the repository root with MODELS set. Writes b6q_tables.json.
B6q1 = P(Yes) for rendering 0's answer with the question shown; B6q8 = mean over the 8 renderings."""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NB", "5000")
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
MN["q32"] = "Qwen2.5-VL-32B"
R = json.load(open(os.path.join(HERE, "recompute_merged.json")))
O = {}
for m in MODELS:
    pt = {}
    for v in VS:
        for l in open(f"results/a3_{v}_{m}.jsonl"):
            r = json.loads(l); pt[f"{v}:{r['instance_id']}"] = r["ptrue_q"]
    for r in P[m]:
        q = pt.get(r["pid"]) or []
        r["B6q1"] = q[0] if q and q[0] is not None else None
        vals = [x for x in q if x is not None]
        r["B6q8"] = float(np.mean(vals)) if vals else None
    rr = [r for r in P[m] if r["B6q1"] is not None]
    x = np.array([r["B6q1"] for r in rr], float); y = np.array([r["y"] for r in rr])
    xn = (x - x.min()) / (x.max() - x.min() + 1e-12); e = ece(xn, y); rg = np.random.default_rng(42)
    bs = [ece(xn[i], y[i]) for i in (rg.integers(0, len(y), len(y)) for _ in range(2000))]
    O[m] = dict(b6q1=AU(P[m], "B6q1"), b6q8=AU(P[m], "B6q8"), d_q1=dA(P[m], "rea", "B6q1"), d_q8=dA(P[m], "rea", "B6q8"),
                ece_q1=(e, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
                r0_q1=dA(P[m], "rea", "B6q1", "y0", NB_SMALL),
                runs={v: dA([r for r in P[m] if r["ds"] == v], "rea", "B6q1", nb=NB_SMALL) for v in VS},
                b3_runs_pos={v: R["R"][f"{m}:{v}"]["rea_b3"][0] > 0 for v in VS})
    print(f"{MN[m]:15s} B6q1 {O[m]['b6q1']:.3f} B6q8 {O[m]['b6q8']:.3f} | REA-B6q1 {fmt(O[m]['d_q1'])} REA-B6q8 {fmt(O[m]['d_q8'])} | "
          f"ECE {e:.3f} | r0 target {fmt(O[m]['r0_q1'])} | runs " + " ".join(fmt(x)[-1] for x in O[m]["runs"].values()))
allr = [dict(r, m=m) for m in MODELS for r in P[m]]
O["mean_q1"] = d_models(allr, "rea", "B6q1")[0]; O["mean_q8"] = d_models(allr, "rea", "B6q8")[0]
print("mean over models REA-B6q1", fmt(O["mean_q1"]), "REA-B6q8", fmt(O["mean_q8"]))
# Holm over the main table with B6 replaced by B6q1
tests = [(h["m"], h["k"], h["d"]) for h in R["Holm"] if h["k"] != "B6"] + [(m, "B6", O[m]["d_q1"]) for m in MODELS]
tests.sort(key=lambda t: t[2][3]); keep = []; stop = False
for i, (m, k, d) in enumerate(tests):
    ok = (not stop) and d[3] <= 0.05 / (len(tests) - i); stop = stop or not ok
    if not ok:
        keep.append((m, k, round(d[0], 3)))
O["holm_n"] = len(tests); O["holm_keep"] = keep
print("Holm", len(tests), "tests; not rejected:", keep)
print("REA-B3 point estimate > 0 in", sum(v for m in MODELS for v in O[m]["b3_runs_pos"].values()), "of", 3 * len(MODELS), "runs")
# real-data v3 with corrected P(True)
for m in MODELS:
    d = f"results/r3_real_{m}"
    rr = build(f"{d}/seed0.jsonl", "data/rendeq_real_anchor_v3/manifest.jsonl", f"{d}/baselines_seed0.jsonl", "real")[0]
    pt = {json.loads(l)["instance_id"]: json.loads(l)["ptrue_q"] for l in open(f"results/a3_real_{m}.jsonl")}
    for r in rr:
        q = pt.get(r["iid"]) or []
        r["B6q1"] = q[0] if q and q[0] is not None else None
    O[f"real_{m}"] = dict(b6q1=AU(rr, "B6q1"), d=dA(rr, "rea", "B6q1", nb=NB_SMALL))
    print(f"  real {MN[m]}: B6q1 {O[f'real_{m}']['b6q1']:.3f} REA minus it {fmt(O[f'real_{m}']['d'])}")
for k in ["B3", "SE", "B1"]:
    print("mean over models without m4, REA minus", k, fmt(R["A"].get("mean_models3_" + k, {}).get("d", [0, 0, 0])))
json.dump(O, open(os.path.join(HERE, "b6q_tables.json"), "w"), indent=1, default=float)
