#!/usr/bin/env python3
"""Answer-token check (2026-12-08): EXAONE-4.5-33B's token log-probability over the answer tokens alone.
CPU only. Needs results/a2_{v}_ex256_merged/seed0.jsonl from slurm/run_e2_exaone_tokens.sh.
Run from the repository root:
    MODELS="ex256" NB=5000 python3 analysis/analyze_e2_exaone.py

Same rules as the paper (recompute_merged.py head). B1 variants per rendering use analyze_audit_gpu.py's own
answer-token rule (tokens after the last "Answer:", up to the first newline, special and blank tokens dropped):
all_mean (= stored B1), ans_mean, ans_sum, ans_min, ans_first. Each is averaged over the renderings, as B1 is.
Reported: (1) reproduction of the stored answers; (2) REA minus each variant over all 1050 instances, with the
variant chosen on v4 and reported on v5+v6 (no selection on the test data), as in A2; (3) the split-half
test of audit_splithalf.py (signals on one half, label = RM correctness of the other half) for the chosen
variant and for ans_mean. Writes analysis/e2_exaone.json."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MODELS", "ex256")
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
gsrc = open(os.path.join(HERE, "analyze_audit_gpu.py")).read()
exec(compile(gsrc[gsrc.index("def answer_idx"):gsrc.index('print("\\nA2. B1 variants')], "audit_gpu[variants]", "exec"))
OUTJ = os.environ.get("OUT_JSON", os.path.join(HERE, "e2_exaone.json"))
O = {"meta": dict(NB=NB, models=MODELS)}
H = [(0, 1, 2, 3), (4, 5, 6, 7)]

for m in MODELS:
    rows = {}
    for v in VS:
        p = f"results/a2_{v}_{m}{SUF}/seed0.jsonl"
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}: run slurm/run_e2_exaone_tokens.sh first")
        for l in open(p):
            x = json.loads(l); rows[(f"{v}:{x['instance_id']}", x["style_idx"])] = x
    n = same_raw = same_ans = 0
    for r in P[m]:
        per = {k: [] for k in VARS}
        for k, a in enumerate(r["ans"]):
            x = rows.get((r["pid"], k))
            vv = variants(x) if x else None
            if x is not None:
                n += 1; same_raw += bool(x.get("reproduced")); same_ans += x.get("parsed_answer_regen") == x.get("parsed_answer")
            for name in VARS:
                per[name].append(None if vv is None else vv.get(name))
        r["_per"] = per
        for name in VARS:
            vals = [z for z in per[name] if z is not None]
            r[name] = float(np.mean(vals)) if vals else None
    v4 = [r for r in P[m] if r["ds"] == "v4"]; rest = [r for r in P[m] if r["ds"] != "v4"]
    best = max(VARS, key=lambda k: AU(v4, k))
    o = dict(n_rows=n, raw_reproduced=same_raw / max(n, 1), answer_reproduced=same_ans / max(n, 1),
             stored_B1=AU(P[m], "B1"), rea=AU(P[m], "rea"), auroc={k: AU(P[m], k) for k in VARS},
             d_all={k: dA(P[m], "rea", k) for k in VARS}, chosen_on_v4=best, d_chosen_v56=dA(rest, "rea", best))
    print(f"{MN[m]}: {n} rows, raw output reproduced {o['raw_reproduced']:.3f}, parsed answer reproduced {o['answer_reproduced']:.3f}")
    print(f"  AUROC REA {o['rea']:.3f} | stored B1 {o['stored_B1']:.3f} | " + " ".join(f"{k} {o['auroc'][k]:.3f}" for k in VARS))
    print("  REA minus: " + " | ".join(f"{k} {fmt(o['d_all'][k])}" for k in VARS))
    print(f"  chosen on v4: {best} -> REA minus it on v5+v6 {fmt(o['d_chosen_v56'])}")
    # split-half, both directions, label = RM correctness of the other half
    sh = {}
    for name in sorted({best, "ans_mean", "all_mean"}):
        S = []
        for r in P[m]:
            for a, b in [(0, 1), (1, 0)]:
                ra, _ = agg([r["ans"][i] for i in H[a]], r["at"]); _, pb = agg([r["ans"][i] for i in H[b]], r["at"])
                vals = [r["_per"][name][i] for i in H[a]]
                if ra is None or pb is None or any(z is None for z in vals):
                    continue
                S.append(dict(pid=r["pid"], rea=ra, sig=float(np.mean(vals)), yout=correct(pb, r["truth"], r["at"])))
        sh[name] = dict(n=len(S), rea=AU(S, "rea", "yout"), sig=AU(S, "sig", "yout"), d=dA(S, "rea", "sig", "yout"))
        print(f"  split-half, unseen-half label: REA {sh[name]['rea']:.3f} vs {name} {sh[name]['sig']:.3f} -> {fmt(sh[name]['d'])}")
    o["splithalf"] = sh
    O[m] = o
json.dump(O, open(OUTJ, "w"), indent=1, default=float)
print("wrote", OUTJ)
