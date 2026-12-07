#!/usr/bin/env python3
"""Red-flag M4 (2026-12-04): build the blind kit for a second annotator (a co-author who has not seen
the key, any model output or the shared-error list).

Items (seed 2030), shuffled together so the strata cannot be told apart:
  conc     the 121 categorical instances with a concentrated error (L-hat = 1) on at least one model,
           recomputed with review_concentrated.py's exact rule; one random rendering each
  conc2    a second, different random rendering of each of the 20 shared-error instances
           (three or more models give the same wrong answer); kept >= 20 items from the first
  control  7 categorical instances per family from A1's random stratum, not in conc, shown on the
           rendering A1 showed (inter-annotator agreement with A1, and a human baseline)
The script stops unless the recomputed per-model counts, the 121 and the 20 match review_concentrated.json.

Writes ../annotation_M4/
  kit/index.html, kit/img/   what the annotator gets: item id, image, question, answer type (NO key, NO
                             model output, NO stratum); the items are inline, so the page also works
                             opened from a folder (file://)
  chart_reading_check.zip    the kit folder, for sending
  key.json                   LOCAL ONLY, never sent or published: item -> instance, rendering, stratum, key,
                             each model's status and wrong answer, tick-fix flag, A1 answer; per-model totals
Run from the repository root:
  MODELS="7b 3b internvl m4 q32" NB=10 python3 analysis/build_M4_kit.py
"""
import glob, json, os, shutil, zipfile
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))
import numpy as np

OUT = os.path.join(HERE, "..", "annotation_M4"); KIT = os.path.join(OUT, "kit")
A1 = os.path.join(HERE, "..", "annotation_A1")
rng = np.random.default_rng(2030)
fold = lambda a: str(a).strip().lower()
TICKFAM = {"bar", "log_axis", "grouped_bar", "stacked_bar"}


def regenerated(fam, st):   # the renderings splice_fixtick.py treats as affected by the tick-locator fix
    return fam in TICKFAM and st.get("library") == "matplotlib" and st.get("bar_orient") == "horizontal" \
        and st.get("tick_density", "normal") != "normal"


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


# ---- 1. the 121 concentrated-error instances, exactly as review_concentrated.py --------------------------
stored = json.load(open(os.path.join(HERE, "review_concentrated.json")))
per_inst = defaultdict(list); status = defaultdict(dict); totals = {}
for m in MODELS:
    conc = ties = wrong = 0
    for r in P[m]:
        if r["at"] != "categorical":
            continue
        if r["y"]:
            status[r["pid"]][m] = dict(s="right"); continue
        v = [fold(a) for a in r["ans"] if a is not None and a != "__UNPARSEABLE__"]
        c = Counter(v); t = fold(r["truth"]); pred = fold(r["pred"]); wrong += 1
        if len({a for a in v if a != t}) == 1:
            tie = c.get(t, 0) == c[pred]
            conc += 1; ties += tie; per_inst[r["pid"]].append((m, pred))
            status[r["pid"]][m] = dict(s="conc", wrong=pred, tie=bool(tie))
        else:
            status[r["pid"]][m] = dict(s="diffuse", wrong=pred)
    totals[m] = dict(wrong=wrong, conc=conc, ties=ties)
    if (conc, ties, wrong) != (stored[m]["conc"], stored[m]["ties"], stored[m]["wrong"]):
        raise SystemExit(f"{m}: recomputed {totals[m]} differs from review_concentrated.json; stopping")
shared = sorted(p for p, v in per_inst.items() if max(Counter(x for _, x in v).values()) >= 3)
if len(per_inst) != stored["n_distinct"] or shared != stored["shared"]:
    raise SystemExit("the 121 instances or the 20 shared ones differ from review_concentrated.json; stopping")
print(f"concentrated instances {len(per_inst)}, shared {len(shared)}: match review_concentrated.json")

man = {}
for v in VS:
    for l in open(f"data/rendeq_{v}_merged/manifest.jsonl"):
        r = json.loads(l); man[f"{v}:{r['instance_id']}"] = r

# ---- 2. A1 answers (annotator 1) for the control stratum ------------------------------------------------
a1key = json.load(open(os.path.join(A1, "key.json")))
a1dirs = glob.glob(os.path.join(A1, "export", "answers", "*", "items"))
assert len(a1dirs) == 1, a1dirs
a1ans = {os.path.basename(f)[:-5].lower(): json.load(open(f)) for f in glob.glob(os.path.join(a1dirs[0], "*.json"))}

# ---- 3. strata ------------------------------------------------------------------------------------------
chosen = []   # (pid, rendering, stratum, extra)
first = {}
for pid in sorted(per_inst):
    k = int(rng.integers(0, len(man[pid]["renderings"]))); first[pid] = k
    chosen.append((pid, k, "conc", {}))
for pid in shared:
    K = len(man[pid]["renderings"]); k = int(rng.integers(0, K - 1)); k = k + (k >= first[pid])
    chosen.append((pid, k, "conc2", {}))
by_fam = defaultdict(list)
for iid, v in sorted(a1key.items()):
    if v["stratum"] == "random" and v["answer_type"] == "categorical" and v["pid"] not in per_inst and iid in a1ans:
        by_fam[v["family"]].append(iid)
for fam in sorted(by_fam):
    for iid in rng.choice(by_fam[fam], 7, replace=False):
        v = a1key[iid]; a = a1ans[iid]
        chosen.append((v["pid"], v["rendering"], "control", dict(a1_item=iid, a1_answer=a.get("a", ""), a1_cant=bool(a.get("u")))))

# ---- 4. shuffle, with the two renderings of a shared instance at least 20 items apart --------------------
for attempt in range(1000):
    order = rng.permutation(len(chosen)); pos = {}
    for n, i in enumerate(order):
        pid, _, st, _ = chosen[i]
        if st in ("conc", "conc2"):
            pos.setdefault(pid, []).append(n)
    if all(abs(p[0] - p[1]) >= 20 for p in pos.values() if len(p) == 2):
        break
else:
    raise SystemExit("could not space the shared pairs")

shutil.rmtree(KIT, ignore_errors=True); os.makedirs(os.path.join(KIT, "img"))
items, key = [], {}
for n, i in enumerate(order):
    pid, k, st, extra = chosen[i]; r = man[pid]; rend = r["renderings"][k]; iid = f"m{n + 1:03d}"
    shutil.copyfile(os.path.join(r["image_dir"], rend["image"]), os.path.join(KIT, "img", f"{iid}.png"))
    items.append({"id": iid, "img": f"img/{iid}.png", "q": r["question"]["text"], "type": r["answer"]["answer_type"]})
    key[iid] = dict(pid=pid, rendering=k, stratum=st, shared=pid in shared, family=r["family"], qtype=r["question"]["qtype"],
                    answer_type=r["answer"]["answer_type"], truth=r["answer"]["value"], library=rend["style"].get("library"),
                    regenerated=regenerated(r["family"], rend["style"]), key_flags=flags_of(r), models=status.get(pid, {}), **extra)
assert all(it["type"] == "categorical" for it in items)
json.dump(dict(meta=dict(seed=2030, n=len(items), strata=dict(Counter(v["stratum"] for v in key.values())), totals=totals,
                         models=list(MODELS)), items=key),
          open(os.path.join(OUT, "key.json"), "w"), indent=1)

# ---- 5. the page: template with the items inline ----------------------------------------------------------
tpl = open(os.path.join(HERE, "M4_page_template.html")).read()
blob = json.dumps(items, separators=(",", ":")).replace("<", "\\u003c")
open(os.path.join(KIT, "index.html"), "w").write(tpl.replace("__ITEMS_JSON__", blob).replace("__N_ITEMS__", str(len(items))))
zp = os.path.join(OUT, "chart_reading_check.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(glob.glob(os.path.join(KIT, "**", "*"), recursive=True)):
        if os.path.isfile(f):
            z.write(f, os.path.join("chart_reading_check", os.path.relpath(f, KIT)))
print(f"{len(items)} items {dict(Counter(v['stratum'] for v in key.values()))}, "
      f"{sum(v['regenerated'] for v in key.values())} on tick-fix regenerated renderings -> {KIT}, {zp}")
