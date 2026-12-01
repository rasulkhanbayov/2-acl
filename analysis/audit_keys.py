#!/usr/bin/env python3
"""X7b (adversarial audit): residual answerability problems found by inspecting consensus-wrong instances.
Flags (from the manifest key and its intermediate reads only, no model output):
  tie      extremum or comparison whose top two values are equal at one decimal (two correct answers)
  near     extremum or comparison whose top two values differ by < 2% relative (hard, but answerable)
  trend    trend-sign question whose endpoint change and regression slope disagree in sign (ambiguous "overall")
Then recomputes the headline contrasts without the 'tie' and 'trend' instances. Run from the repository root."""
import os, json
from collections import Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NB", "2000")
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
flags = {}
for v in VS:
    for l in open(f"data/rendeq_{v}_merged/manifest.jsonl"):
        r = json.loads(l); q = r["question"]; reads = r["answer"].get("reads") or {}
        pid = f"{v}:{r['instance_id']}"; f = set()
        if q["qtype"] in ("extremum", "comparison") and len(reads) >= 2:
            vals = sorted((float(x) for x in reads.values() if isinstance(x, (int, float))), reverse=(q.get("params", {}).get("which") != "min"))
            if q["qtype"] == "comparison" or q.get("params", {}).get("which") == "max":
                vals = sorted(vals, reverse=True)
            else:
                vals = sorted(vals)
            a, b = vals[0], vals[1]
            if round(a, 1) == round(b, 1):
                f.add("tie")
            elif abs(a - b) / max(abs(a), abs(b), 1e-9) < 0.02:
                f.add("near")
        if q["qtype"] == "trend_sign":
            d = reads.get("last", 0) - reads.get("first", 0); s = reads.get("slope", 0)
            if d * s < 0 or d == 0:
                f.add("trend")
        flags[pid] = f
cnt = Counter(x for f in flags.values() for x in f)
fam = Counter((pid.split(":")[1].split("-")[0] + "/" + pid.split(":")[1].split("-")[1], x) for pid, f in flags.items() for x in f)
print("flag counts over 1050:", dict(cnt)); print("by family/qtype:", dict(fam))
bad = {p for p, f in flags.items() if f & {"tie", "trend"}}
out = dict(counts=dict(cnt), by=dict((f"{a}|{b}", c) for (a, b), c in fam.items()), n_excluded=len(bad), models={})
for m in MODELS:
    keep = [r for r in P[m] if r["pid"] not in bad]; drop = [r for r in P[m] if r["pid"] in bad]
    o = dict(acc_flagged=float(np.mean([r["y"] for r in drop])) if drop else None,
             rm_single=dM(keep, "y", "single"), rea_b1=dA(keep, "rea", "B1"), rea_b1_all=dA(P[m], "rea", "B1"))
    cat = [r for r in keep if r["at"] == "categorical" and r["B1"] is not None]
    wm = [r for r in cat if r["y"] == 0]
    Ls = []
    for r in wm:
        c = Counter(valid(r["ans"], "categorical")); k = sum(c.values())
        r["L"] = (1 - c.get(fold(r["truth"]), 0) / k) / (c.most_common(1)[0][1] / k); Ls.append(r["L"])
    conc = [r for r in wm if np.isclose(r["L"], 1.0)]
    pos = [r for r in cat if r["y"] == 1]
    o["share_L1"] = float(np.mean(np.isclose(Ls, 1.0))); o["n_conc"] = len(conc)
    o["conc_b1_minus_rea"] = dA(pos + conc, "B1", "rea")
    out["models"][m] = o
    print(f"  {MN[m]:14s} flagged acc(RM) {o['acc_flagged']:.2f} | without flagged: RM-single {fmt(o['rm_single'])} REA-B1 {fmt(o['rea_b1'])} "
          f"(all {fmt(o['rea_b1_all'])}) | L=1 share {o['share_L1']:.2f} conc n={len(conc)} B1-REA {fmt(o['conc_b1_minus_rea'])}")
json.dump(out, open(os.path.join(HERE, "audit_keys.json"), "w"), indent=1, default=float)
print("excluded instances:", len(bad))
