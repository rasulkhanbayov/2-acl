#!/usr/bin/env python3
"""Analyse the adversarial-audit GPU experiments (A2, A3, A4, R3, A5). CPU only. Run from the repository root
after slurm/run_audit_gpu.sh has finished for the models in MODELS (default: 7b 3b internvl m4):

    NB=5000 python3 analysis/analyze_audit_gpu.py

Executes the head of recompute_merged.py verbatim (same matching, tolerance and drop rules, same pools P).
Sections are skipped, with a note, for models whose outputs are missing. Writes audit_gpu.json and prints a log.

A2  B1 at full strength: per-rendering token log-probs -> five variants (all tokens = stored B1, answer tokens
    only: mean, sum, min, first). Variant chosen per model on v4 by AUROC, reported on v5+v6 (no selection
    on the test data), plus every variant on all three instantiations.
A3  P(True) with the question shown: rendering 0 (B6q1) and the mean over 8 renderings (B6q8), vs REA.
A4  strong pixel augmentations vs exact re-rendering (target rendering-0 correctness, as in the mild arm),
    and each augmentation's accuracy (does it keep the answer?).
R3  real-data anchor v3 (fixed horizontal-bar mapping): RM gains and REA vs every baseline.
A5  PlotQA's own image: accuracy against the re-renders, and whether agreement among the 8 re-renders
    (or with the original answer) flags a wrong answer on the original image better than its token log-prob.
"""
import json, os
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "recompute_merged[head]", "exec"))
G = {}


def have(*paths):
    return all(os.path.exists(p) and os.path.getsize(p) > 0 for p in paths)


# ------------------------------------------------------------------------------------------ A2
def answer_idx(toks, special):
    text, starts = "", []
    for t in toks:
        starts.append(len(text)); text += t
    j = text.lower().rfind("answer:")
    begin = j + len("answer:") if j >= 0 else 0
    out = []
    for i, (s, t, sp) in enumerate(zip(starts, toks, special)):
        if s < begin or sp or not t.strip():
            continue
        if out and "\n" in t:
            break
        out.append(i)
    return out


VARS = ["all_mean", "ans_mean", "ans_sum", "ans_min", "ans_first"]


def variants(row):
    lps, toks, sp = row.get("token_logprobs"), row.get("tokens"), row.get("token_special")
    if not lps or not toks:
        return None
    idx = answer_idx(toks, sp or [False] * len(toks))
    v = {"all_mean": float(np.mean(lps))}
    if idx:
        a = [lps[i] for i in idx]
        v.update(ans_mean=float(np.mean(a)), ans_sum=float(np.sum(a)), ans_min=float(np.min(a)), ans_first=float(a[0]))
    return v


print("\nA2. B1 variants from per-token log-probs")
G["A2"] = {}
for m in MODELS:
    rows = {}
    ok = True
    for v in VS:
        changed = {json.loads(l)["instance_id"] for l in open(f"data/rendeq_{v}_fixed/manifest_changed.jsonl")}
        for key, keep in [("unch", lambda i: i not in changed), ("fixed", lambda i: i in changed)]:
            p = f"results/a2_{v}_{key}_{m}/seed0.jsonl"
            if not have(p) and have(f"results/r2_{v}_{key}_{m}/seed0.jsonl"):
                p = f"results/r2_{v}_{key}_{m}/seed0.jsonl"   # q32's main runs saved token log-probs directly
            if not have(p):
                ok = False; break
            for l in open(p):
                r = json.loads(l)
                if keep(r["instance_id"]):
                    rows[(f"{v}:{r['instance_id']}", r["style_idx"])] = r
    if not ok:
        print(f"  {MN[m]}: A2 outputs missing, skipped"); continue
    same = n = 0
    for r in P[m]:
        for k, a in enumerate(r["ans"]):
            x = rows.get((r["pid"], k))
            if x is None:
                continue
            n += 1; same += x["parsed_answer"] == a
            vv = variants(x)
            for name in VARS:
                r.setdefault("_v_" + name, []).append(None if vv is None else vv.get(name))
    for r in P[m]:
        for name in VARS:
            vals = [x for x in r.get("_v_" + name, []) if x is not None]
            r[name] = float(np.mean(vals)) if vals else None
    v4 = [r for r in P[m] if r["ds"] == "v4"]; rest = [r for r in P[m] if r["ds"] != "v4"]
    best = max(VARS, key=lambda k: AU(v4, k))
    o = dict(reproduced=same / max(n, 1), n=n, chosen_on_v4=best,
             auroc={k: AU(P[m], k) for k in VARS}, rea=AU(P[m], "rea"),
             d_all={k: dA(P[m], "rea", k) for k in VARS}, d_chosen_v56=dA(rest, "rea", best),
             d_chosen_all=dA(P[m], "rea", best))
    G["A2"][m] = o
    print(f"  {MN[m]}: answers reproduced {o['reproduced']:.3f} | AUROC " + " ".join(f"{k} {o['auroc'][k]:.3f}" for k in VARS)
          + f" | REA {o['rea']:.3f}\n    chosen on v4: {best} -> REA minus it on v5+v6 {fmt(o['d_chosen_v56'])}, all {fmt(o['d_chosen_all'])}")
ms = [m for m in MODELS if m in G["A2"]]
if ms:
    sub = [r for m in ms for r in P[m] if r.get("ans_mean") is not None]
    G["A2"]["mean_models_ans_mean"] = d_models(sub, "rea", "ans_mean")[0]
    print(f"  mean over models REA minus answer-token mean: {fmt(G['A2']['mean_models_ans_mean'])}")

# ------------------------------------------------------------------------------------------ A3
print("\nA3. P(True) with the question shown")
G["A3"] = {}
for m in MODELS:
    if not all(have(f"results/a3_{v}_{m}.jsonl") for v in VS):
        print(f"  {MN[m]}: A3 outputs missing, skipped"); continue
    pt = {}
    for v in VS:
        for l in open(f"results/a3_{v}_{m}.jsonl"):
            r = json.loads(l); pt[f"{v}:{r['instance_id']}"] = r["ptrue_q"]
    for r in P[m]:
        q = pt.get(r["pid"]) or []
        r["B6q1"] = q[0] if q and q[0] is not None else None
        vals = [x for x in q if x is not None]
        r["B6q8"] = float(np.mean(vals)) if vals else None
    o = dict(b6_old=AU(P[m], "B6"), b6q1=AU(P[m], "B6q1"), b6q8=AU(P[m], "B6q8"), rea=AU(P[m], "rea"),
             d_q1=dA(P[m], "rea", "B6q1"), d_q8=dA(P[m], "rea", "B6q8"), d_q8_minus_b1=dA(P[m], "B6q8", "B1"))
    G["A3"][m] = o
    print(f"  {MN[m]}: old B6 {o['b6_old']:.3f} | with question: 1 rendering {o['b6q1']:.3f}, 8 renderings {o['b6q8']:.3f} | "
          f"REA {o['rea']:.3f} | REA-B6q1 {fmt(o['d_q1'])} REA-B6q8 {fmt(o['d_q8'])}")

# ------------------------------------------------------------------------------------------ A4
print("\nA4. Strong pixel augmentations vs exact re-rendering (target: rendering-0 correctness)")
G["A4"] = {}
NAMES = ["identity", "rotate_strong", "crop15", "downscale40", "invert", "jpeg10", "blur2.5", "translate_strong"]
for m in MODELS:
    if not all(have(f"results/a4_{v}_{m}/seed0.jsonl") for v in VS):
        print(f"  {MN[m]}: A4 outputs missing, skipped"); continue
    S = []
    for v in VS:
        S += build(f"results/a4_{v}_{m}/seed0.jsonl", f"data/rendeq_{v}_strongaug/manifest.jsonl", None, v)[0]
    g = {r["pid"]: r for r in S}
    rr = [dict(pid=r["pid"], rea=r["rea"], strong=g[r["pid"]]["rea"], y0=r["y0"], rm=r["y"], rmstrong=g[r["pid"]]["y"])
          for r in P[m] if r["pid"] in g]
    per_aug = {}
    for k, name in enumerate(NAMES):
        vals = [correct(r["ans"][k], r["truth"], r["at"]) for r in S if len(r["ans"]) > k]
        per_aug[name] = float(np.mean(vals))
    o = dict(n=len(rr), rea_rr=AU(rr, "rea", "y0"), rea_strong=AU(rr, "strong", "y0"), d=dA(rr, "rea", "strong", "y0"),
             rm_rr=float(np.mean([r["rm"] for r in rr])), rm_strong=float(np.mean([r["rmstrong"] for r in rr])),
             d_acc=dM(rr, "rm", "rmstrong"), per_aug_acc=per_aug,
             mild=dict(rea_aug=R_J.get(m, {}).get("rea_aug") if (R_J := json.load(open(os.path.join(HERE, "recompute_merged.json"))).get("J")) else None))
    G["A4"][m] = o
    print(f"  {MN[m]} N={o['n']}: REA re-render {o['rea_rr']:.3f} strong {o['rea_strong']:.3f} diff {fmt(o['d'])} "
          f"(mild arm {o['mild']['rea_aug']}) | RM acc {o['rm_rr']:.3f} vs {o['rm_strong']:.3f} {fmt(o['d_acc'])}")
    print("     accuracy per augmentation: " + " ".join(f"{k} {x:.2f}" for k, x in per_aug.items()))

# ------------------------------------------------------------------------------------------ R3
print("\nR3. Real-data anchor v3 (fixed mapping)")
G["R3"] = {}
REAL3 = {}
for m in MODELS:
    d = f"results/r3_real_{m}"
    if not have(f"{d}/seed0.jsonl", f"{d}/baselines_seed0.jsonl"):
        print(f"  {MN[m]}: R3 outputs missing, skipped"); continue
    rr = build(f"{d}/seed0.jsonl", "data/rendeq_real_anchor_v3/manifest.jsonl", f"{d}/baselines_seed0.jsonl", "real")[0]
    for r in rr:
        r["m"] = m
    REAL3[m] = rr; rb = [r for r in rr if r["has_bl"]]
    o = dict(n=len(rr), single=float(np.mean([r["single"] for r in rr])), rm=float(np.mean([r["y"] for r in rr])),
             sc=float(np.mean([r["sc"] for r in rb])), rm_minus_single=dM(rr, "y", "single"), rm_minus_sc=dM(rb, "y", "sc"),
             rea=AU(rr, "rea"), sig={k: dict(auroc=AU(rr, k), d=dA(rr, "rea", k)) for k, _ in SIG},
             by_family={f: dict(n=len(x), rm_minus_single=dM(x, "y", "single", NB_SMALL), d_b1=dA(x, "rea", "B1", nb=NB_SMALL))
                        for f in ["bar", "line"] for x in [[r for r in rr if r["fam"] == f]]})
    G["R3"][m] = o
    print(f"  {MN[m]} N={o['n']}: single {o['single']:.3f} SC {o['sc']:.3f} RM {o['rm']:.3f} RM-single {fmt(o['rm_minus_single'])} "
          f"RM-SC {fmt(o['rm_minus_sc'])} | REA {o['rea']:.3f} " + " ".join(f"{k} {x['auroc']:.3f}({fmt(x['d'])})" for k, x in o["sig"].items()))
if REAL3:
    allr = [r for rr in REAL3.values() for r in rr]
    G["R3"]["mean_models_B1"] = d_models(allr, "rea", "B1")[0]
    print(f"  mean over models REA-B1 {fmt(G['R3']['mean_models_B1'])}")

# ------------------------------------------------------------------------------------------ A5
print("\nA5. PlotQA's own image")
G["A5"] = {}
orig_key = {json.loads(l)["instance_id"]: json.loads(l) for l in open("data/rendeq_real_original/manifest.jsonl")}
for m in MODELS:
    p = f"results/a5_orig_{m}/seed0.jsonl"
    if not have(p) or m not in REAL3:
        print(f"  {MN[m]}: A5 outputs missing, skipped"); continue
    o_rows = {json.loads(l)["instance_id"]: json.loads(l) for l in open(p)}
    rr = []
    for r in REAL3[m]:
        x = o_rows.get(r["iid"]); k = orig_key.get(r["iid"])
        if x is None or k is None:
            continue
        at = r["at"]; oa = x["parsed_answer"]
        vo = valid([oa], at)
        vals = valid(r["ans"], at)
        support = float(np.mean([agree(vo[0], z, at) for z in vals])) if vo and vals else 0.0
        vv = variants(x) or {}
        rr.append(dict(pid=r["pid"], fam=r["fam"], y_orig=correct(oa, r["truth"], at), B1o=x.get("mean_token_logprob"),
                       B1o_ans=vv.get("ans_mean"), rea=r["rea"], support=support, B1=r["B1"], single=r["single"], rm=r["y"]))
    rr = [x for x in rr if x["B1o"] is not None]
    o = dict(n=len(rr), acc_orig=float(np.mean([x["y_orig"] for x in rr])), acc_rerender=float(np.mean([x["single"] for x in rr])),
             acc_rm=float(np.mean([x["rm"] for x in rr])), d_orig_minus_rerender=dM(rr, "y_orig", "single"),
             d_rm_minus_orig=dM(rr, "rm", "y_orig"),
             auroc=dict(rea=AU(rr, "rea", "y_orig"), support=AU(rr, "support", "y_orig"), b1_orig=AU(rr, "B1o", "y_orig"),
                        b1_orig_ans=AU([x for x in rr if x["B1o_ans"] is not None], "B1o_ans", "y_orig"), b1_rerender=AU(rr, "B1", "y_orig")),
             d_rea_b1o=dA(rr, "rea", "B1o", "y_orig"), d_support_b1o=dA(rr, "support", "B1o", "y_orig"))
    G["A5"][m] = o
    print(f"  {MN[m]} N={o['n']}: accuracy original {o['acc_orig']:.3f}, re-render {o['acc_rerender']:.3f} "
          f"(orig minus it {fmt(o['d_orig_minus_rerender'])}), RM over re-renders {o['acc_rm']:.3f} (minus orig {fmt(o['d_rm_minus_orig'])})")
    print(f"     predicting the original-image answer: REA {o['auroc']['rea']:.3f} support {o['auroc']['support']:.3f} "
          f"own B1 {o['auroc']['b1_orig']:.3f} | REA-B1o {fmt(o['d_rea_b1o'])} support-B1o {fmt(o['d_support_b1o'])}")

json.dump(G, open(os.path.join(HERE, "audit_gpu.json"), "w"), indent=1,
          default=lambda o: o.tolist() if hasattr(o, "tolist") else (float(o) if isinstance(o, np.floating) else str(o)))
print("\nwrote audit_gpu.json")
