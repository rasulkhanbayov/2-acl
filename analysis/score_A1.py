#!/usr/bin/env python3
"""Score the A1 human answerability audit.

1. Export the answers (from the annotation page):
     collection answers                 -> one doc per annotator id
     collection answers/<id>/items      -> that annotator's answers, one doc per item
   into  ../annotation_A1/export/answers/<id>/items/<item>.json
2. python3 score_A1.py   (from analysis/)

Grading uses the paper's rule: numeric within 5% of the key (1e-6 when the key is 0), categorical
after trimming and case folding. "Can't answer" counts as not matching the key.
Decision rule (audit A1): the claim stands if >= 95% of random-stratum items match.
"""
import glob, json, math, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "annotation_A1")
key = json.load(open(os.path.join(KIT, "key.json")))


def num(x):
    try:
        return float(str(x).replace(",", "").replace(" ", "").rstrip("%"))
    except ValueError:
        return None


def correct(ans, truth, at):
    if ans is None or ans == "":
        return 0
    if at == "categorical":
        return int(str(ans).strip().lower() == str(truth).strip().lower())
    p, t = num(ans), num(truth)
    if p is None or t is None:
        return 0
    return int(abs(p - t) < 1e-6) if abs(t) < 1e-9 else int(abs(p - t) / abs(t) <= 0.05)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


ann = defaultdict(dict)
for f in glob.glob(os.path.join(KIT, "export", "answers", "*", "items", "*.json")):
    uid = f.split(os.sep)[-3]; doc = json.load(open(f)); doc = doc.get("data", doc)
    ann[uid][os.path.basename(f)[:-5]] = doc
print(f"{len(ann)} annotators: " + ", ".join(f"{u[:10]}… {len(v)} items" for u, v in ann.items()))
out = {}
for uid, ans in ann.items():
    res = defaultdict(list)
    for iid, k in key.items():
        if iid not in ans:
            continue
        a = ans[iid]; ok = 0 if a.get("u") else correct(a.get("a"), k["truth"], k["answer_type"])
        res[k["stratum"]].append(ok); res[f"fam:{k['family']}"].append(ok) if k["stratum"] == "random" else None
        res["cant"].append(int(bool(a.get("u"))))
    o = {s: wilson(sum(v), len(v)) + (len(v),) for s, v in res.items()}
    out[uid] = o
    r = o.get("random", (float("nan"),) * 4)
    print(f"  {uid[:10]}…: random-stratum match {r[0]:.3f} [{r[1]:.3f},{r[2]:.3f}] n={r[3]} | flagged "
          f"{o.get('flagged', (float('nan'),)*4)[0]:.3f} | can't-answer rate {o['cant'][0]:.3f}")
    print("     by family (random):", {s[4:]: f"{v[0]:.2f} (n={v[3]})" for s, v in sorted(o.items()) if s.startswith("fam:")})
uids = list(ann)
if len(uids) >= 2:
    a, b = ann[uids[0]], ann[uids[1]]; both = [i for i in key if i in a and i in b]
    agree = [int((a[i].get("u") and b[i].get("u")) or (not a[i].get("u") and not b[i].get("u") and
             correct(a[i].get("a"), b[i].get("a"), key[i]["answer_type"]))) for i in both]
    print(f"  inter-annotator agreement on {len(both)} shared items: {sum(agree) / max(len(agree), 1):.3f}")
    bad = [i for i in both if not a[i].get("u") and not b[i].get("u") and correct(a[i]["a"], b[i]["a"], key[i]["answer_type"])
           and not correct(a[i]["a"], key[i]["truth"], key[i]["answer_type"])]
    print(f"  items where both annotators agree with each other but not with the key: {len(bad)}")
    for i in bad:
        print(f"     {i} {key[i]['pid']} r{key[i]['rendering']} key={key[i]['truth']} annotators={a[i]['a']}")
    out["_agreement"] = dict(n=len(both), rate=sum(agree) / max(len(agree), 1), key_suspects=bad)
json.dump(out, open(os.path.join(HERE, "score_A1.json"), "w"), indent=1, default=str)
