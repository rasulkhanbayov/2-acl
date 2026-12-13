"""Concentrated errors (L-hat = 1) by question type, for Section 6.2 'Where agreement fails'.

Comparison and trend-sign questions offer two answers, so a wrong mode there is concentrated
by construction unless the model names a third item. Extremum questions can spread errors.
Reproduces the paper's per-model shares (52-77%, 216 concentrated in all) and splits them.

Run from the repository root:  MODELS="7b 3b internvl m4 q32" NB=10 python3 analysis/audit_lhat_qtype.py
"""
import os, re
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
head = src[:src.index("# ------------------------------------------------------------------------------ N. counts")]
exec(compile(head, "recompute_merged_head", "exec"))
def lhat(r):
    v = valid(r["ans"], "categorical"); c = Counter(v); k = len(v)
    return (1 - c.get(fold(r["truth"]), 0) / k) / (c.most_common(1)[0][1] / k), c, k
print("model | qtype | wrong-mode n | L=1 n (share) | unanimous wrong | mean #distinct wrong answers")
tot = defaultdict(lambda: [0,0,0])
for m in MODELS:
    cat = [r for r in P[m] if r["at"] == "categorical" and r["B1"] is not None]
    by = defaultdict(list)
    for r in cat:
        if r["y"] == 0:
            L, c, k = lhat(r); t = fold(r["truth"])
            by[r["qt"]].append((L, c, k, t))
    allw = sum(len(v) for v in by.values()); allc = sum(sum(np.isclose(x[0],1) for x in v) for v in by.values())
    print(f"{MN[m]} ALL {allw} {allc} ({allc/allw:.2f})")
    for qt, v in sorted(by.items()):
        n1 = sum(np.isclose(x[0], 1) for x in v)
        un = sum(x[1].most_common(1)[0][1] == x[2] for x in v)
        nd = np.mean([len([a for a in x[1] if a != x[3]]) for x in v])
        print(f"   {qt:11s} {len(v):4d} {n1:4d} ({n1/len(v):.2f}) unanimous {un:3d} distinct-wrong {nd:.2f}")
        tot[qt][0] += len(v); tot[qt][1] += n1; tot[qt][2] += un
print("POOLED over models:", {k: (v[0], v[1], round(v[1]/v[0], 2), v[2]) for k, v in tot.items()})
cnt = Counter((r["qt"]) for r in P[MODELS[0]] if r["at"] == "categorical")
print("categorical instances by qtype:", dict(cnt))
