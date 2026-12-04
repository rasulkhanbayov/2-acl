#!/usr/bin/env python3
"""Review-period experiments M5, m1 and m5 (2026-12-01): analysis of results/rv_{v}_{m}.jsonl, written by
compute_review_signals.py (slurm/run_review_gpu.sh). CPU only.

  M5  B3 and semantic entropy from 8 samples at temperature 1.0 (Table 3 uses 0.7):
      REA minus each against RM correctness (Table 3's target), and matched, with B3 and SE
      scored against the correctness of their own SC answer at T=1.0. Also how often samples vary.
  m1  P(True) for the RM answer: rendering 0 only (one call) and the mean over 8 renderings.
  m5  Standard verbalized confidence (answer shown), for rendering 0's answer and for the RM answer.
Every new signal is scored against RM correctness; the rendering-0-answer signals also against
rendering-0 correctness. Each stored RM answer must equal recompute_merged.py's, or the script stops.
Writes review_gpu.json. Run from the repository root:
  MODELS="7b 3b internvl m4 q32" NB=5000 python3 analysis/analyze_review_gpu.py"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
NBR = int(os.environ.get("NB", 2000))

# ---- join the new outputs onto the pooled records --------------------------------------------------
avail = []
for m in MODELS:
    paths = [f"results/rv_{v}_{m}.jsonl" for v in VS]
    if not all(os.path.exists(p) and sum(1 for _ in open(p)) == 350 for p in paths):
        print(f"[skip] {m}: review outputs incomplete"); continue
    rv = {}
    for v, p in zip(VS, paths):
        for l in open(p):
            x = json.loads(l); rv[f"{v}:{x['instance_id']}"] = x
    bad = 0
    for r in P[m]:
        r["m"] = m; x = rv[r["pid"]]
        k = x["rm_key"]
        same = (k is not None and abs(k - r["pred"]) < 1e-12) if r["at"] == "numeric" else (k == r["pred"])
        bad += not same
        b = x["b3t10_answers"]
        r["B3t1"] = agg(b, r["at"])[0]
        r["SEt1"] = negH(b, r["at"]) if b else None
        _, scp = agg(b, r["at"], kmin=1)
        r["sct1"] = correct(scp, r["truth"], r["at"]) if scp is not None else 0   # as the stored T=0.7 sc
        r["vary07"] = None if r.get("B3") is None else int(r["B3"] < 1)
        r["vary10"] = None if r["B3t1"] is None else int(r["B3t1"] < 1)
        pt = [v_ for v_ in x["ptrue_rm"] if v_ is not None]
        r["PTrm0"] = x["ptrue_rm"][0]; r["PTrm8"] = float(np.mean(pt)) if pt else None
        r["VCr0"] = x["vconf_r0"]; r["VCrm"] = x["vconf_rm"]
    # Table 3's P(True) (question shown, rendering 0's answer) and its 8-rendering mean, exactly as b6q_tables.py.
    # The pooled field B6 is the earlier P(True) without the question, not the one the paper reports.
    pq = {}
    for v in VS:
        for l in open(f"results/a3_{v}_{m}.jsonl"):
            y_ = json.loads(l); pq[f"{v}:{y_['instance_id']}"] = y_["ptrue_q"]
    for r in P[m]:
        q = pq.get(r["pid"]) or []
        r["B6q1"] = q[0] if q and q[0] is not None else None
        vals = [z for z in q if z is not None]
        r["B6q8"] = float(np.mean(vals)) if vals else None
    if bad:
        raise SystemExit(f"{m}: {bad} stored RM answers differ from recompute_merged.py; stopping")
    avail.append(m)
print("models with complete review outputs:", avail)


def boot2(recs_by_m, a, ya, b, yb, nb, seed=42):
    """Per-model AUROC(a; ya) - AUROC(b; yb), and the mean over models, resampling instances jointly."""
    ms = list(recs_by_m)
    ids = sorted(set().union(*[{r["pid"] for r in recs_by_m[m]} for m in ms])); ci = {c: i for i, c in enumerate(ids)}
    G = {}
    for m in ms:
        rr = recs_by_m[m]; ix = -np.ones(len(ids), int)
        for j, r in enumerate(rr):
            ix[ci[r["pid"]]] = j
        G[m] = (ix, np.array([r[a] for r in rr], float), np.array([r[ya] for r in rr], int),
                np.array([r[b] for r in rr], float), np.array([r[yb] for r in rr], int))

    def delta(m, sel):
        _, xa, ta, xb, tb = G[m]
        if not (0 < ta[sel].sum() < len(sel) and 0 < tb[sel].sum() < len(sel)):
            return None
        return auroc(xa[sel], ta[sel]) - auroc(xb[sel], tb[sel])
    pt = {m: delta(m, np.arange(len(recs_by_m[m]))) for m in ms}
    rg = np.random.default_rng(seed); bs = {m: [] for m in ms}; bm = []
    for _ in range(nb):
        pick = rg.integers(0, len(ids), len(ids)); ds = []
        for m in ms:
            sel = G[m][0][pick]; sel = sel[sel >= 0]; d = delta(m, sel); bs[m].append(d)
            if d is not None:
                ds.append(d)
        bm.append(np.mean(ds) if len(ds) == len(ms) else None)

    def summ(p, x):
        x = np.array([v for v in x if v is not None]); lo, hi = np.percentile(x, [2.5, 97.5]); f0 = float(np.mean(x <= 0))
        return (float(p), float(lo), float(hi), float(min(1.0, 2 * min(f0, 1 - f0))))
    return {m: summ(pt[m], bs[m]) for m in ms}, summ(np.mean(list(pt.values())), bm)


def comp(name, a, ya, b, yb, keep=lambda r: True):
    """REA-style comparison a (target ya) minus b (target yb) for every model, plus means."""
    by_m = {m: [r for r in P[m] if keep(r) and all(r.get(k) is not None for k in (a, ya, b, yb))] for m in avail}
    per, mean = boot2(by_m, a, ya, b, yb, NBR)
    o = {"per_model": {m: dict(d=per[m], n=len(by_m[m]), auc_a=AU(by_m[m], a, ya), auc_b=AU(by_m[m], b, yb)) for m in avail},
         "mean": mean}
    if "m4" in avail and len(avail) > 1:
        o["mean_no_m4"] = boot2({m: v for m, v in by_m.items() if m != "m4"}, a, ya, b, yb, NBR)[1]
    line = " ".join(f"{m}:{o['per_model'][m]['auc_b']:.3f}/{fmt(per[m])}" for m in avail)
    print(f"  {name:38s} {line} | mean {fmt(mean)}" + (f" | no Gemma {fmt(o['mean_no_m4'])}" if "mean_no_m4" in o else ""))
    return o


OUT = {"meta": dict(NB=NBR, models=avail, seed=42)}
print(f"\nAUROC of the new signal / REA minus it, bootstrap {NBR}")
print("M5: temperature 1.0")
OUT["M5"] = dict(
    b3t1_vs_rm=comp("REA - B3 at T=1.0 (both vs RM)", "rea", "y", "B3t1", "y"),
    set1_vs_rm=comp("REA - SE at T=1.0 (both vs RM)", "rea", "y", "SEt1", "y"),
    b3t1_matched=comp("REA - B3 at T=1.0 (B3 vs own SC)", "rea", "y", "B3t1", "sct1"),
    set1_matched=comp("REA - SE at T=1.0 (SE vs own SC)", "rea", "y", "SEt1", "sct1"),
    b3t07_vs_rm=comp("REA - B3 at T=0.7 (Table 3, check)", "rea", "y", "B3", "y"),
)
OUT["M5"]["diversity"] = {m: dict(vary_t07=float(np.mean([r["vary07"] for r in P[m] if r["vary07"] is not None])),
                                  vary_t10=float(np.mean([r["vary10"] for r in P[m] if r["vary10"] is not None])),
                                  sc_acc_t07=float(np.mean([r["sc"] for r in P[m] if r["has_bl"]])),
                                  sc_acc_t10=float(np.mean([r["sct1"] for r in P[m] if r["sct1"] is not None])),
                                  rm_acc=float(np.mean([r["y"] for r in P[m]]))) for m in avail}
for m, o in OUT["M5"]["diversity"].items():
    print(f"  {MN[m]:15s} samples vary on {o['vary_t07']:.3f} (T=0.7) -> {o['vary_t10']:.3f} (T=1.0) | "
          f"SC acc {o['sc_acc_t07']:.3f} -> {o['sc_acc_t10']:.3f} | RM acc {o['rm_acc']:.3f}")
print("m1: P(True) for the RM answer")
OUT["m1"] = dict(
    ptrm0=comp("REA - P(True|RM), rendering 0", "rea", "y", "PTrm0", "y"),
    ptrm8=comp("REA - P(True|RM), mean of 8", "rea", "y", "PTrm8", "y"),
    b6q1=comp("REA - B6 (r0 answer, Table 3, check)", "rea", "y", "B6q1", "y"),
    b6q8=comp("REA - B6, mean of 8 own answers (App.)", "rea", "y", "B6q8", "y"),
    rm_vs_r0=comp("P(True): RM answer - r0 answer", "PTrm0", "y", "B6q1", "y"),
    rm_vs_r0_8=comp("P(True), 8 renderings: RM - own", "PTrm8", "y", "B6q8", "y"),
)
print("m5: standard verbalized confidence")
OUT["m5"] = dict(
    vcrm=comp("REA - verbalized, RM answer", "rea", "y", "VCrm", "y"),
    vcr0=comp("REA - verbalized, r0 answer (vs RM)", "rea", "y", "VCr0", "y"),
    vcr0_matched=comp("REA - verbalized, r0 answer (vs r0)", "rea", "y", "VCr0", "y0"),
    b2=comp("REA - B2 (no answer, Table 3, check)", "rea", "y", "B2", "y"),
)
OUT["m5"]["distinct_values"] = {m: dict(VCrm=len({r["VCrm"] for r in P[m] if r["VCrm"] is not None}),
                                        VCr0=len({r["VCr0"] for r in P[m] if r["VCr0"] is not None}),
                                        share_at_max_VCrm=float(np.mean([r["VCrm"] == max(x["VCrm"] for x in P[m] if x["VCrm"] is not None)
                                                                         for r in P[m] if r["VCrm"] is not None])))
                                for m in avail}
print("  distinct verbalized values:", {m: o for m, o in OUT["m5"]["distinct_values"].items()})

# Table 3 consistency: the stored comparisons must be reproduced on the same records
st = json.load(open(os.path.join(HERE, "recompute_merged.json")))["A"]
bq = json.load(open(os.path.join(HERE, "b6q_tables.json")))
checks = [("B3", OUT["M5"]["b3t07_vs_rm"], lambda m: st[m]["B3"]["auroc"]),
          ("B2", OUT["m5"]["b2"], lambda m: st[m]["B2"]["auroc"]),
          ("B6q1", OUT["m1"]["b6q1"], lambda m: bq[m]["b6q1"]),
          ("B6q8", OUT["m1"]["b6q8"], lambda m: bq[m]["b6q8"])]
for k, sec, want_f in checks:
    for m in avail:
        got, want = sec["per_model"][m]["auc_b"], want_f(m)
        if abs(got - want) > 1e-12:
            raise SystemExit(f"{m} {k}: AUROC {got} does not reproduce the stored {want}; stopping")
print("Stored AUROCs reproduced exactly on every model: B3, B2 (Table 3), B6q1 (Table 3's P(True)), B6q8 (App. M).")

def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = run
    return adj


# Holm at alpha 0.05 within each new family of per-model tests (the matched T=0.7 family is in rescore_sc_target.py)
OUT["holm"] = {}
for fam, keys in [("M5_vs_rm", [("M5", "b3t1_vs_rm"), ("M5", "set1_vs_rm")]),
                  ("M5_matched", [("M5", "b3t1_matched"), ("M5", "set1_matched")]),
                  ("m1", [("m1", "ptrm0"), ("m1", "ptrm8")]),
                  ("m5", [("m5", "vcrm"), ("m5", "vcr0_matched")])]:
    labs = [(s, k, m) for s, k in keys for m in avail]
    adj = holm([OUT[s][k]["per_model"][m]["d"][3] for s, k, m in labs])
    OUT["holm"][fam] = {f"{k}:{m}": dict(d=OUT[s][k]["per_model"][m]["d"][0], p=OUT[s][k]["per_model"][m]["d"][3], p_holm=a)
                        for (s, k, m), a in zip(labs, adj)}
    print(f"Holm {fam}: " + " ".join(f"{lab}{'*' if v['p_holm'] < 0.05 else ''}" for lab, v in OUT["holm"][fam].items()))
json.dump(OUT, open(os.path.join(HERE, "review_gpu.json"), "w"), indent=1, default=float)
print("wrote review_gpu.json")
