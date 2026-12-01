#!/usr/bin/env python3
"""Adversarial audit A1 (2026-11-29): build the human answerability kit.

Sample (seed 2029):
  random stratum  : 20 instances per family from the merged pools v4-v6, one random rendering each (140)
  flagged stratum : every instance flagged by audit_keys.py (ties, ambiguous trends, near ties < 2%),
                    one random rendering each, minus any already drawn above
Items are shuffled together so annotators cannot tell the strata apart.

Writes ../annotation_A1/
  items.json   what the page shows: item id, image file, question, answer type (NO key, NO model output)
  img/         the selected PNGs, renamed by item id
  key.json     LOCAL ONLY, never published: item id -> instance, rendering, family, stratum, flags, answer key
Run from the repository root:  python3 analysis/build_A1_kit.py
"""
import json, os, shutil
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "annotation_A1")
rng = np.random.default_rng(2029)
man = {}
for v in ["v4", "v5", "v6"]:
    for l in open(f"data/rendeq_{v}_merged/manifest.jsonl"):
        r = json.loads(l); man[f"{v}:{r['instance_id']}"] = r
by_fam = defaultdict(list)
for pid, r in man.items():
    by_fam[r["family"]].append(pid)

# flags, recomputed with the same rules as audit_keys.py
def flags_of(r):
    q = r["question"]; reads = r["answer"].get("reads") or {}; f = []
    if q["qtype"] in ("extremum", "comparison") and len(reads) >= 2:
        vals = [float(x) for x in reads.values() if isinstance(x, (int, float))]
        vals = sorted(vals) if (q["qtype"] == "extremum" and q.get("params", {}).get("which") == "min") else sorted(vals, reverse=True)
        a, b = vals[0], vals[1]
        if round(a, 1) == round(b, 1):
            f.append("tie")
        elif abs(a - b) / max(abs(a), abs(b), 1e-9) < 0.02:
            f.append("near")
    if q["qtype"] == "trend_sign":
        d = reads.get("last", 0) - reads.get("first", 0)
        if d * reads.get("slope", 0) < 0 or d == 0:
            f.append("trend")
    return f

chosen = []
for fam in sorted(by_fam):
    for pid in rng.choice(sorted(by_fam[fam]), 20, replace=False):
        chosen.append((pid, "random"))
taken = {p for p, _ in chosen}
flagged = sorted(p for p, r in man.items() if flags_of(r) and p not in taken)
chosen += [(p, "flagged") for p in flagged]
order = rng.permutation(len(chosen))
os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
items, key = [], {}
for n, i in enumerate(order):
    pid, stratum = chosen[i]; r = man[pid]
    k = int(rng.integers(0, len(r["renderings"])))
    iid = f"q{n + 1:03d}"
    src = os.path.join(r["image_dir"], r["renderings"][k]["image"])
    shutil.copyfile(src, os.path.join(OUT, "img", f"{iid}.png"))
    items.append({"id": iid, "img": f"img/{iid}.png", "q": r["question"]["text"], "type": r["answer"]["answer_type"]})
    key[iid] = {"pid": pid, "rendering": k, "family": r["family"], "qtype": r["question"]["qtype"], "stratum": stratum,
                "flags": flags_of(r), "answer_type": r["answer"]["answer_type"], "truth": r["answer"]["value"],
                "library": r["renderings"][k]["style"].get("library")}
json.dump(items, open(os.path.join(OUT, "items.json"), "w"), indent=0)
json.dump(key, open(os.path.join(OUT, "key.json"), "w"), indent=1)
print(f"{len(items)} items ({sum(1 for _, s in chosen if s == 'random')} random, {len(flagged)} flagged) -> {OUT}")
