#!/usr/bin/env python3
"""merge_pools.py -- assemble the post-audit (bf16, answerability-fixed) pools. CPU only.

Run from the repository root after slurm/run_rerun_bf16.sh (and, optionally,
run_fourth_model.sh) have finished:

    python3 merge_pools.py                    # 3b 7b internvl
    python3 merge_pools.py --models m4        # the fourth model
    python3 merge_pools.py --dry-run          # report which sources exist, write nothing

For each model m and instantiation v in v4, v5, v6 it writes
    results/{v}_{m}_merged/{seed0.jsonl, baselines_seed0.jsonl, seed0_scored_full.jsonl}
    results/{v}_aug_{m}_merged/{seed0.jsonl, seed0_scored_full.jsonl}      (pixel arm; m4 via run_pixel_m4.sh)
and once per instantiation
    data/rendeq_{v}_merged/manifest.jsonl          (each record gains "image_dir")
    data/rendeq_{v}_aug_merged/manifest.jsonl

Sources (see run_rerun_bf16.sh):
  changed instances   : results/r2_{v}_fixed_{m}/            pixel: results/r2_{v}_fixed_aug_{m}/
  unchanged, 3b       : results/{v}_3b/ (always bf16)        pixel v4: results/v4_augcontrol_3b/
  unchanged, 7b / ivl : results/r2_{v}_unch_{m}/ (bf16) + baselines from results/{v}_{m}/
                                                             pixel: results/r2_{v}_aug_unch_{m}/
  unchanged, m4       : results/r2_{v}_unch_m4/
Every merged pool must contain each of the 350 instance ids exactly once, or the script stops.
"""
import argparse
import json
import os
import sys

VS = ["v4", "v5", "v6"]


def jl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def ids_of(path):
    return {r["instance_id"] for r in jl(path)}


def pick(path, keep):
    return [r for r in jl(path) if r["instance_id"] in keep]


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def check(rows, expected, what, per_instance=True):
    got = [r["instance_id"] for r in rows]
    ids = set(got)
    if ids != expected:
        sys.exit(f"[merge] {what}: {len(ids)} ids, expected {len(expected)} "
                 f"(missing {len(expected - ids)}, extra {len(ids - expected)})")
    if per_instance and len(got) != len(ids):
        sys.exit(f"[merge] {what}: duplicate instance rows")


def sources(m, v):
    """(unchanged dir for preds+scored, unchanged baselines file, changed dir)."""
    if m == "3b":
        unch = f"results/{v}_3b"
        return unch, f"{unch}/baselines_seed0.jsonl", f"results/r2_{v}_fixed_{m}"
    if m in ("7b", "internvl"):
        return f"results/r2_{v}_unch_{m}", f"results/{v}_{m}/baselines_seed0.jsonl", f"results/r2_{v}_fixed_{m}"
    unch = f"results/r2_{v}_unch_{m}"
    return unch, f"{unch}/baselines_seed0.jsonl", f"results/r2_{v}_fixed_{m}"


def aug_sources(m, v):
    if v == "v4":
        unch = "results/v4_augcontrol_3b" if m == "3b" else f"results/r2_v4_aug_unch_{m}"
    else:
        unch = f"results/r2_{v}_aug_unch_{m}"
    return unch, f"results/r2_{v}_fixed_aug_{m}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["3b", "7b", "internvl"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for v in VS:
        changed = ids_of(f"data/rendeq_{v}_fixed/manifest_changed.jsonl")
        allids = ids_of(f"data/rendeq_{v}/manifest.jsonl")
        unch = allids - changed
        # merged manifests
        man = [dict(r, image_dir=f"data/rendeq_{v}/images") for r in pick(f"data/rendeq_{v}/manifest.jsonl", unch)]
        man += [dict(r, image_dir=f"data/rendeq_{v}_fixed/images") for r in jl(f"data/rendeq_{v}_fixed/manifest_changed.jsonl")]
        check(man, allids, f"{v} manifest")
        aug_unch_man = f"data/rendeq_{v}_augcontrol/manifest.jsonl"
        aug = [dict(r, image_dir=f"data/rendeq_{v}_augcontrol/images") for r in pick(aug_unch_man, unch)]
        aug += [dict(r, image_dir=f"data/rendeq_{v}_fixed_augcontrol/images")
                for r in jl(f"data/rendeq_{v}_fixed_augcontrol/manifest.jsonl")]
        check(aug, allids, f"{v} pixel manifest")
        if not a.dry_run:
            write(f"data/rendeq_{v}_merged/manifest.jsonl", man)
            write(f"data/rendeq_{v}_aug_merged/manifest.jsonl", aug)
        for m in a.models:
            u_dir, u_bl, c_dir = sources(m, v)
            need = [f"{u_dir}/seed0.jsonl", f"{u_dir}/seed0_scored_full.jsonl", u_bl,
                    f"{c_dir}/seed0.jsonl", f"{c_dir}/baselines_seed0.jsonl", f"{c_dir}/seed0_scored_full.jsonl"]
            missing = [p for p in need if not os.path.exists(p)]
            if missing:
                print(f"[merge] {v} {m}: MISSING {missing}")
            elif not a.dry_run:
                out = f"results/{v}_{m}_merged"
                preds = pick(f"{u_dir}/seed0.jsonl", unch) + pick(f"{c_dir}/seed0.jsonl", changed)
                check(preds, allids, f"{v} {m} predictions", per_instance=False)
                for name, uf, cf in [("baselines_seed0.jsonl", u_bl, f"{c_dir}/baselines_seed0.jsonl"),
                                     ("seed0_scored_full.jsonl", f"{u_dir}/seed0_scored_full.jsonl",
                                      f"{c_dir}/seed0_scored_full.jsonl")]:
                    rows = pick(uf, unch) + pick(cf, changed)
                    check(rows, allids, f"{v} {m} {name}")
                    write(f"{out}/{name}", rows)
                write(f"{out}/seed0.jsonl", preds)
                print(f"[merge] {v} {m}: wrote {out} ({len(unch)} unchanged + {len(changed)} changed)")
            else:
                print(f"[merge] {v} {m}: all sources present")
            ua, ca = aug_sources(m, v)
            need = [f"{ua}/seed0.jsonl", f"{ua}/seed0_scored_full.jsonl", f"{ca}/seed0.jsonl", f"{ca}/seed0_scored_full.jsonl"]
            missing = [p for p in need if not os.path.exists(p)]
            if missing:
                print(f"[merge] {v} {m} pixel: MISSING {missing}")
            elif not a.dry_run:
                out = f"results/{v}_aug_{m}_merged"
                for name in ["seed0.jsonl", "seed0_scored_full.jsonl"]:
                    rows = pick(f"{ua}/{name}", unch) + pick(f"{ca}/{name}", changed)
                    check(rows, allids, f"{v} {m} pixel {name}", per_instance=(name != "seed0.jsonl"))
                    write(f"{out}/{name}", rows)
                print(f"[merge] {v} {m} pixel: wrote {out}")
            else:
                print(f"[merge] {v} {m} pixel: all sources present")


if __name__ == "__main__":
    main()
