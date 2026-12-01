"""Per-instance data for the figures, rebuilt from the raw per-rendering rows with the same rules
as ../analysis/recompute_merged.py: categorical answers match after trimming and case folding,
numeric agreement is the share within tau=5% of the median, RM is the mode (first-seen tie-break)
or the median, and instances with fewer than two parseable renderings are dropped."""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))   # repository root
sys.path.insert(0, ROOT)
from rendereq_metrics import rea_categorical, rea_numeric, rm_categorical, rm_numeric  # noqa: E402

UNP = "__UNPARSEABLE__"
MODELS = ["7b", "3b", "internvl", "m4", "q32"]
MLABEL = {"7b": "Qwen2.5-VL-7B", "3b": "Qwen2.5-VL-3B", "internvl": "InternVL2-8B", "m4": "Gemma-3-12B", "q32": "Qwen2.5-VL-32B"}
MSHORT = {"7b": "7B", "3b": "3B", "internvl": "IVL-8B", "m4": "G-12B", "q32": "32B"}
# validated with the dataviz palette validator (light surface), every PAIR of the five passing; markers add a second cue
MCOLOR = {"7b": "#2E6DB4", "3b": "#14967F", "internvl": "#9A4D8E", "m4": "#B8860B", "q32": "#C7462F"}
MMARK = {"7b": "o", "3b": "^", "internvl": "s", "m4": "D", "q32": "v"}


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return None


def fold(a):
    return str(a).strip().lower()


def valid(answers, at):
    out = []
    for a in answers:
        if a is None or a == UNP:
            continue
        if at == "numeric":
            v = num(a)
            if v is not None:
                out.append(v)
        else:
            out.append(fold(a))
    return out


def correct(pred, truth, at, tau=0.05):
    if pred is None or pred == UNP:
        return 0
    if at == "categorical":
        return int(fold(pred) == fold(truth))
    p, t = num(pred), num(truth)
    if p is None or t is None:
        return 0
    return int(abs(p - t) < 1e-6) if abs(t) < 1e-9 else int(abs(p - t) / abs(t) <= tau)


def load_instances(model, suffix="_merged", sets=("v4", "v5", "v6")):
    out = []
    for ds in sets:
        man = {}
        for line in open(os.path.join(ROOT, "data", f"rendeq_{ds}{suffix}", "manifest.jsonl"), encoding="utf-8"):
            r = json.loads(line); man[r["instance_id"]] = r
        g = defaultdict(dict)
        for line in open(os.path.join(ROOT, "results", f"{ds}_{model}{suffix}", "seed0.jsonl"), encoding="utf-8"):
            r = json.loads(line); g[r["instance_id"]][r["style_idx"]] = r
        for iid, rows in g.items():
            rows = [rows[i] for i in sorted(rows)]
            at = man[iid]["answer"]["answer_type"]; tv = man[iid]["answer"]["value"]
            v = valid([r["parsed_answer"] for r in rows], at)
            if len(v) < 2:
                continue
            if at == "numeric":
                rea, pred = float(rea_numeric(v)), float(rm_numeric(v))
            else:
                rea, pred = float(rea_categorical(v)), rm_categorical(v)
            z = correct(pred, tv, at)
            L = None
            if at == "categorical" and not z:
                c = Counter(v)
                L = (1 - c.get(fold(tv), 0) / len(v)) / (c.most_common(1)[0][1] / len(v))
            out.append(dict(pid=f"{ds}:{iid}", at=at, rea=rea, z=z, L=L,
                            single=float(np.mean([correct(x, tv, at) for x in v]))))
    return out
