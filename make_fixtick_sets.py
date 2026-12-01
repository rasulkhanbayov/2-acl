#!/usr/bin/env python3
"""Tick-locator fix (2026-11-29): write the subset manifests the follow-up GPU job needs.

A rendering is AFFECTED when it is a horizontal matplotlib bar-type chart with tick_density != normal
(see rendeq_generator._apply_grid_ticks). After the fixed images have been swapped in, this writes to
data/fixtick/:
  {v}_{unch|fixed}_rend.jsonl      instances with >=1 affected rendering, renderings restricted to the affected ones
                                   (main inference re-run; style_idx comes from each rendering's index)
  {v}_{unch|fixed}_r0.jsonl        full records of instances whose rendering 0 is affected (baselines B2-B6 re-run)
  aug_{v}_{unch|fixed}_r0.jsonl    the mild pixel-arm records of those instances (their 8 augmentations of rendering 0)
  saug_{v}_r0.jsonl                the strong pixel-arm records of those instances
  real_rend.jsonl / real_r0.jsonl  the same for the real-data anchor v3
  summary.json
Run from the repository root after the images are fixed.
"""
import json, os
from collections import Counter

FAM = {"bar", "log_axis", "grouped_bar", "stacked_bar"}
OUT = "data/fixtick"


def bad(fam, st):
    return fam in FAM and st.get("library") == "matplotlib" and st.get("bar_orient") == "horizontal" and st.get("tick_density", "normal") != "normal"


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def write(p, rows):
    with open(p, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True); S = Counter()
    for v in ["v4", "v5", "v6"]:
        changed = {r["instance_id"] for r in jl(f"data/rendeq_{v}_fixed/manifest_changed.jsonl")}
        r0_ids = {}
        for key, man in [("unch", f"data/rendeq_{v}/manifest_unchanged.jsonl"), ("fixed", f"data/rendeq_{v}_fixed/manifest_changed.jsonl")]:
            rows = jl(man); rend, r0 = [], []
            for r in rows:
                aff = [x for x in r["renderings"] if bad(r["family"], x["style"])]
                if aff:
                    rend.append(dict(r, renderings=aff)); S[f"{v}_{key}_renderings"] += len(aff)
                if bad(r["family"], r["renderings"][0]["style"]):
                    r0.append(r); r0_ids[r["instance_id"]] = key
            write(f"{OUT}/{v}_{key}_rend.jsonl", rend); write(f"{OUT}/{v}_{key}_r0.jsonl", r0)
            S[f"{v}_{key}_instances"] = len(rend); S[f"{v}_{key}_r0"] = len(r0)
        # mild pixel arm: v4 unchanged lives in rendeq_v4_augcontrol/manifest_unchanged.jsonl, v5/v6 unchanged in manifest.jsonl
        aug_unch = f"data/rendeq_{v}_augcontrol/manifest_unchanged.jsonl" if v == "v4" else f"data/rendeq_{v}_augcontrol/manifest.jsonl"
        for key, man in [("unch", aug_unch), ("fixed", f"data/rendeq_{v}_fixed_augcontrol/manifest.jsonl")]:
            rows = [r for r in jl(man) if r0_ids.get(r["instance_id"]) == key]
            write(f"{OUT}/aug_{v}_{key}_r0.jsonl", rows); S[f"aug_{v}_{key}_r0"] = len(rows)
        rows = [r for r in jl(f"data/rendeq_{v}_strongaug/manifest.jsonl") if r["instance_id"] in r0_ids]
        write(f"{OUT}/saug_{v}_r0.jsonl", rows); S[f"saug_{v}_r0"] = len(rows)
    rows = jl("data/rendeq_real_anchor_v3/manifest.jsonl")
    rend = [dict(r, renderings=[x for x in r["renderings"] if bad(r["family"], x["style"])]) for r in rows]
    rend = [r for r in rend if r["renderings"]]
    r0 = [r for r in rows if bad(r["family"], r["renderings"][0]["style"])]
    write(f"{OUT}/real_rend.jsonl", rend); write(f"{OUT}/real_r0.jsonl", r0)
    S["real_renderings"] = sum(len(r["renderings"]) for r in rend); S["real_instances"] = len(rend); S["real_r0"] = len(r0)
    json.dump(dict(S), open(f"{OUT}/summary.json", "w"), indent=1)
    print(json.dumps(dict(S), indent=1))


if __name__ == "__main__":
    main()
