#!/usr/bin/env python3
"""M4 second-annotator check: score the answers exactly as ../annotation_M4/PLAN.md fixes (written before
any answer was collected). CPU only, no model outputs needed beyond those stored in key.json.

Answers come from exactly one annotator, in one of two forms:
  ../annotation_M4/export/answers/<id>/items/<item>.json   claude.ai page (Claude exports the db collection
                                                           "answers/<id>/items" with db_list)
  --answers FILE                                           offline copy: the chart_reading_answers.json the
                                                           page downloads
Run from analysis/:  python3 score_M4.py [--answers FILE] [--out score_M4.json] [--allow-incomplete]
"""
import argparse, glob, json, math, os
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "annotation_M4")
fold = lambda a: str(a).strip().lower()


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, c - h, c + h)


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int); po = float(np.mean(a == b))
    pe = float(np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b)))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def load_answers(path):
    if path:
        got = json.load(open(path)).get("answers", {}); src = [path]
    else:
        dirs = glob.glob(os.path.join(KIT, "export", "answers", "*", "items"))
        if len(dirs) != 1:
            raise SystemExit(f"expected exactly one annotator under export/answers, found {len(dirs)}; pass --answers")
        got = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(dirs[0], "*.json"))}; src = dirs
    return {k.lower(): dict(a=str(v.get("a", "")), u=bool(v.get("u")), r=str(v.get("r", "")), n=str(v.get("n", ""))) for k, v in got.items()}, src


def category(rec, v):
    if rec["u"]:
        return "cant:" + (rec["r"] or "unspecified")
    if fold(rec["a"]) == fold(v["truth"]):
        return "key"
    wrong = {s["wrong"] for s in v["models"].values() if s.get("s") == "conc"}
    return "models" if fold(rec["a"]) in wrong else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers"); ap.add_argument("--out", default=os.path.join(HERE, "score_M4.json"))
    ap.add_argument("--allow-incomplete", action="store_true")
    a = ap.parse_args()
    K = json.load(open(os.path.join(KIT, "key.json"))); items, totals = K["items"], K["meta"]["totals"]
    ans, src = load_answers(a.answers)
    missing = sorted(set(items) - set(ans)); extra = sorted(set(ans) - set(items))
    print(f"answers from {src}: {len(ans)} | missing {len(missing)} | unknown ids {len(extra)}")
    if extra or (missing and not a.allow_incomplete):
        raise SystemExit("incomplete or foreign answers; stopping (use --allow-incomplete for an interim look)")
    O = dict(meta=dict(source=src, n_answered=len(ans), n_missing=len(missing)))
    cat = {i: category(ans[i], v) for i, v in items.items() if i in ans}
    O["cant_reasons"] = dict(Counter(c for c in cat.values() if c.startswith("cant")))

    # 1. baseline on controls; 3. concentrated outcomes; difference with a bootstrap interval
    ctrl = [i for i, v in items.items() if v["stratum"] == "control" and i in cat]
    conc = [i for i, v in items.items() if v["stratum"] == "conc" and i in cat]
    yc = np.array([cat[i] == "key" for i in ctrl], float); yk = np.array([cat[i] == "key" for i in conc], float)
    O["control_key_agreement"] = wilson(int(yc.sum()), len(yc))
    O["conc_outcomes"] = dict(Counter("cant" if cat[i].startswith("cant") else cat[i] for i in conc), n=len(conc))
    O["conc_key_agreement"] = wilson(int(yk.sum()), len(yk))
    rg = np.random.default_rng(42)
    bs = [yk[rg.integers(0, len(yk), len(yk))].mean() - yc[rg.integers(0, len(yc), len(yc))].mean() for _ in range(5000)]
    O["conc_minus_control"] = (float(yk.mean() - yc.mean()), *map(float, np.percentile(bs, [2.5, 97.5])))

    # 2. inter-annotator agreement with A1 on the controls
    def iaa(ids):
        agree = [(ans[i]["u"] and items[i]["a1_cant"]) or (not ans[i]["u"] and not items[i]["a1_cant"]
                 and fold(ans[i]["a"]) == fold(items[i]["a1_answer"])) for i in ids]
        c2 = [cat[i] == "key" for i in ids]
        c1 = [(not items[i]["a1_cant"]) and fold(items[i]["a1_answer"]) == fold(items[i]["truth"]) for i in ids]
        return dict(n=len(ids), raw_agreement=float(np.mean(agree)), kappa_correct=kappa(c1, c2),
                    a1_key_agreement=float(np.mean(c1)), m4_key_agreement=float(np.mean(c2)))
    O["iaa_controls"] = iaa(ctrl)
    O["iaa_controls_not_regenerated"] = iaa([i for i in ctrl if not items[i]["regenerated"]])

    # 4. the 20 shared instances over both renderings
    by_pid = defaultdict(list)
    for i, v in items.items():
        if v["stratum"] in ("conc", "conc2") and i in cat:
            by_pid[v["pid"]].append(i)
    sh = {}
    for p, ids in by_pid.items():
        v = items[ids[0]]
        if v["shared"]:
            cs = [cat[i] for i in ids]
            sh[p] = dict(cats=cs, flagged=bool(v["key_flags"]), key_both=all(c == "key" for c in cs) and len(cs) == 2,
                         key_one=sum(c == "key" for c in cs) == 1, models_any="models" in cs, cant_any=any(c.startswith("cant") for c in cs))
    O["shared"] = {grp: dict(n=len(L), **{k: sum(x[k] for x in L) for k in ("key_both", "key_one", "models_any", "cant_any")})
                   for grp, L in [("all", list(sh.values())), ("flagged", [x for x in sh.values() if x["flagged"]]),
                                  ("unflagged", [x for x in sh.values() if not x["flagged"]])]}
    O["shared_detail"] = sh

    # 5. concentrated share per model after exclusion, with and without exact ties
    E1 = {p for p, ids in by_pid.items() if any(cat[i] == "models" or cat[i].startswith("cant") for i in ids)}
    E2 = {p for p, ids in by_pid.items() if any(cat[i] != "key" for i in ids)}
    status = {items[ids[0]]["pid"]: items[ids[0]]["models"] for ids in by_pid.values()}

    def shares(excl):
        out = {}
        for m, t in totals.items():
            ec = ew = et = 0
            for p in excl:
                s = status[p].get(m, {})
                if s.get("s") == "conc":
                    ec += 1; ew += 1; et += bool(s.get("tie"))
                elif s.get("s") == "diffuse":
                    ew += 1
            out[m] = dict(share=(t["conc"] - ec) / (t["wrong"] - ew),
                          share_no_ties=(t["conc"] - t["ties"] - (ec - et)) / (t["wrong"] - t["ties"] - (ew - et)), excluded_wrong=ew)
        lo = min(x["share_no_ties"] for x in out.values()); hi = max(x["share"] for x in out.values())
        return dict(per_model=out, range=(lo, hi), stands=bool(lo >= 0.40 and hi <= 0.80))
    O["share_none"] = shares(set()); O["share_E1"] = shares(E1); O["share_E2"] = shares(E2)
    O["E1"] = sorted(E1); O["E2"] = sorted(E2)
    stored = json.load(open(os.path.join(HERE, "review_concentrated.json")))
    for m in totals:
        if abs(O["share_none"]["per_model"][m]["share"] - stored[m]["share"]) > 1e-12 or \
           abs(O["share_none"]["per_model"][m]["share_no_ties"] - stored[m]["share_no_ties"]) > 1e-12:
            raise SystemExit(f"{m}: unexcluded share does not reproduce review_concentrated.json; stopping")

    f = lambda w: f"{w[0]:.3f} [{w[1]:.3f},{w[2]:.3f}]"
    print(f"controls: human = key {f(O['control_key_agreement'])} (n={len(ctrl)})")
    print(f"concentrated: human = key {f(O['conc_key_agreement'])}, outcomes {O['conc_outcomes']}")
    print(f"conc - control {O['conc_minus_control'][0]:+.3f} [{O['conc_minus_control'][1]:+.3f},{O['conc_minus_control'][2]:+.3f}]")
    print(f"inter-annotator (controls): {O['iaa_controls']}")
    print(f"shared: {O['shared']}")
    print(f"can't-answer reasons: {O['cant_reasons']}")
    for k in ("share_none", "share_E1", "share_E2"):
        s = O[k]; print(f"{k}: range {s['range'][0]:.3f}-{s['range'][1]:.3f} | stands {s['stands']} | " +
                        " ".join(f"{m} {v['share']:.3f}/{v['share_no_ties']:.3f}" for m, v in s["per_model"].items()))
    json.dump(O, open(a.out, "w"), indent=1, default=float); print("wrote", a.out)


if __name__ == "__main__":
    main()
