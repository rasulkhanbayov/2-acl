#!/usr/bin/env python3
"""Red-flag m4 (2026-12-07): EXAONE-4.5-33B, a fourth model family, on the paper's pools. CPU only.

Model keys: ex256 = the answers that hit the 64-token cap regenerated at 256 tokens (
retry_truncated.py, slurm/run_exaone.sh retry), the reported run; ex = the 64-token run, for reference.
Every rule is the paper's own (recompute_merged.py head): unparseable answers dropped, instances with fewer than
two parseable answers excluded, target = RM correctness, cluster bootstrap over instances (seed 42).
P(True) is the corrected one with the question shown, from results/a3_{v}_{m}.jsonl (B6q1 = rendering 0,
B6q8 = mean over the 8 renderings), as in b6q_tables.py. B2, B3 and semantic entropy come from the 64-token
baseline run; B4 and B5 are not reported, since most of their answers are cut off at 64 tokens.
Holm within each model over REA minus B1, P(True), B2, B3 and semantic entropy.
Run from the repository root:
  MODELS="ex256 ex" NB=5000 python3 analysis/analyze_m4_exaone.py
Writes analysis/m4_exaone.json (never b6q_tables.json or recompute_merged.json).
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
import numpy as np

OUTJ = os.environ.get("OUT_JSON", os.path.join(HERE, "m4_exaone.json"))
O = {"meta": dict(NB=NB, models=MODELS)}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


for m in MODELS:
    o = O[m] = {}
    # parse rates over the raw rows, main and pixel pools
    for arm, pat in (("main", "results/{v}_{m}_merged/seed0.jsonl"), ("pixel", "results/{v}_aug_{m}_merged/seed0.jsonl")):
        rows = [json.loads(l) for v in VS for l in open(pat.format(v=v, m=m))]
        ar = [r for r in rows if r["qtype"] == "arithmetic"]
        o[f"parse_{arm}"] = float(np.mean([r["parsed_answer"] != UNP for r in rows]))
        o[f"parse_{arm}_arith"] = float(np.mean([r["parsed_answer"] != UNP for r in ar]))
        o[f"parse_{arm}_min_run"] = min(float(np.mean([r["parsed_answer"] != UNP for r in map(json.loads, open(pat.format(v=v, m=m)))])) for v in VS)
    o["dropped"] = 3 * 350 - len(P[m])
    bl = [json.loads(l) for v in VS for l in open(f"results/{v}_{m}_merged/baselines_seed0.jsonl")]
    o["baseline_unparseable"] = {k: float(np.mean([x == UNP for r in bl for x in (r.get(k) or [])])) for k in ("b3_answers", "b4_answers", "b5_answers")}
    # corrected P(True)
    pt = {}
    for v in VS:
        for l in open(f"results/a3_{v}_{m}.jsonl"):
            r = json.loads(l); pt[f"{v}:{r['instance_id']}"] = r["ptrue_q"]
    for r in P[m]:
        q = pt.get(r["pid"]) or []
        r["B6q1"] = q[0] if q and q[0] is not None else None
        vals = [x for x in q if x is not None]
        r["B6q8"] = float(np.mean(vals)) if vals else None
    rr = P[m]; rb = [r for r in rr if r["has_bl"]]
    o["n"] = len(rr)
    o["acc"] = dict(single=float(np.mean([r["single"] for r in rr])), rm=float(np.mean([r["y"] for r in rr])),
                    r0=float(np.mean([r["y0"] for r in rr])), sc=float(np.mean([r["sc"] for r in rb])),
                    rm_minus_single=dM(rr, "y", "single"), rm_minus_sc=dM(rb, "y", "sc"),
                    disagree=float(np.mean([r["rea"] < 1 for r in rr])))
    o["auroc"] = {"REA": AU(rr, "rea")}
    o["d"] = {}
    for k in ("B1", "B6q1", "B6q8", "B2", "B3", "SE"):
        pid, a, b, yy = paired(rr, "rea", k)
        o["auroc"][k] = auroc(b, yy); o["d"][k] = dA(rr, "rea", k)
    ks = ["B1", "B6q1", "B2", "B3", "SE"]
    o["holm"] = dict(zip(ks, holm([o["d"][k][3] for k in ks])))
    o["runs_rea_b1"] = {v: dA([r for r in rr if r["ds"] == v], "rea", "B1", nb=NB_SMALL) for v in VS}
    o["runs_gain"] = {v: dM([r for r in rr if r["ds"] == v], "y", "single", nb=NB_SMALL) for v in VS}
    # pixel arm, as section J of recompute_merged.py (target = rendering-0 correctness)
    g = {r["pid"]: r for r in PIX[m]}
    px = [dict(pid=r["pid"], ds=r["ds"], rea=r["rea"], aug=g[r["pid"]]["rea"], y0=r["y0"], rm=r["y"], rmaug=g[r["pid"]]["y"])
          for r in rr if r["pid"] in g]
    o["pixel"] = dict(n=len(px), rea_rr=AU(px, "rea", "y0"), rea_aug=AU(px, "aug", "y0"), d_rea=dA(px, "rea", "aug", "y0"),
                      rm_rr=float(np.mean([r["rm"] for r in px])), rm_aug=float(np.mean([r["rmaug"] for r in px])),
                      d_acc=dM(px, "rm", "rmaug"))

    a, A_, D, pxo = o["acc"], o["auroc"], o["d"], o["pixel"]
    print(f"\n== {m} ({MN.get(m, m)})  N={o['n']} (dropped {o['dropped']})")
    print(f"  parse main {o['parse_main']:.4f} (arithmetic {o['parse_main_arith']:.3f}, lowest run {o['parse_main_min_run']:.4f}) | "
          f"pixel {o['parse_pixel']:.4f} (lowest run {o['parse_pixel_min_run']:.4f}) | baseline unparseable "
          + " ".join(f"{k[:2]} {x:.3f}" for k, x in o["baseline_unparseable"].items()))
    print(f"  accuracy: r0 {a['r0']:.3f} single {a['single']:.3f} SC {a['sc']:.3f} RM {a['rm']:.3f} | RM-single {fmt(a['rm_minus_single'])} "
          f"| RM-SC {fmt(a['rm_minus_sc'])} | sets with disagreement {a['disagree']:.2f}")
    print(f"  AUROC vs RM correctness: REA {A_['REA']:.3f}")
    for k in ("B1", "B6q1", "B6q8", "B2", "B3", "SE"):
        print(f"    {k:5s} {A_[k]:.3f}  REA minus it {fmt(D[k])}" + (f"  Holm p={o['holm'][k]:.4f}" if k in o["holm"] else ""))
    print("  per run REA-B1: " + " | ".join(f"{v} {fmt(x)}" for v, x in o["runs_rea_b1"].items()))
    print("  per run RM-single: " + " | ".join(f"{v} {fmt(x)}" for v, x in o["runs_gain"].items()))
    print(f"  pixel arm N={pxo['n']}: REA re-render {pxo['rea_rr']:.3f} pixel {pxo['rea_aug']:.3f} diff {fmt(pxo['d_rea'])} | "
          f"RM acc {pxo['rm_rr']:.3f} vs {pxo['rm_aug']:.3f} diff {fmt(pxo['d_acc'])}")
json.dump(O, open(OUTJ, "w"), indent=1, default=float)
print("wrote", OUTJ)
