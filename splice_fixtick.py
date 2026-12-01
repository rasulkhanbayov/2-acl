#!/usr/bin/env python3
"""Tick-locator fix (2026-11-29): splice the re-run rows from slurm/run_fixtick.sh into every pool.
CPU only. Run from the repository root after run_fixtick.sh finished for the given models:

    python3 splice_fixtick.py 3b 7b internvl m4

For each model and each pool that exists, the pool is first copied to a *_pretick backup (once), then:
  main pools     results/{v}_{m}_merged/            affected renderings replaced; baselines of instances whose
                                                    rendering 0 was affected replaced; rescored
  mild pixel     results/{v}_aug_{m}_merged/        instances whose rendering 0 was affected replaced; rescored
  A2             results/a2_{v}_{unch|fixed}_{m}/   affected renderings replaced (rows carry token log-probs)
  A3             results/a3_{v}_{m}.jsonl           instances with an affected rendering replaced
  A4 strong      results/a4_{v}_{m}/                instances whose rendering 0 was affected replaced; rescored
  real anchor    results/r3_real_{m}/, a3_real_{m}  as for the main pools
Every affected rendering must have a new row, or the script stops before writing that pool.
"""
import json, os, shutil, subprocess, sys

FAM = {"bar", "log_axis", "grouped_bar", "stacked_bar"}


def bad(fam, st):
    return fam in FAM and st.get("library") == "matplotlib" and st.get("bar_orient") == "horizontal" and st.get("tick_density", "normal") != "normal"


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def write(p, rows):
    with open(p, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def backup(path):
    b = path.rstrip("/") + "_pretick"
    if os.path.exists(path) and not os.path.exists(b):
        (shutil.copytree if os.path.isdir(path) else shutil.copyfile)(path, b)


def replace_rows(path, new_rows, key, must=None, what=""):
    old = jl(path)
    if not old:
        print(f"  [skip] {what}: {path} missing"); return False
    newk = {key(r): r for r in new_rows}
    if must is not None:
        missing = must - set(newk)
        if missing:
            sys.exit(f"  [stop] {what}: {len(missing)} affected keys have no re-run row, e.g. {sorted(missing)[:3]}")
    backup(path)
    hit = 0; out = []
    for r in old:
        k = key(r)
        if k in newk:
            out.append(newk[k]); hit += 1
        else:
            out.append(r)
    write(path, out); print(f"  [ok] {what}: {hit} rows replaced in {path}")
    return True


def replace_instances(path, new_rows, ids, what=""):
    old = jl(path)
    if not old:
        print(f"  [skip] {what}: {path} missing"); return False
    got = {r["instance_id"] for r in new_rows}
    if ids - got:
        sys.exit(f"  [stop] {what}: {len(ids - got)} instances have no re-run rows")
    backup(path)
    out = [r for r in old if r["instance_id"] not in ids] + [r for r in new_rows if r["instance_id"] in ids]
    write(path, out); print(f"  [ok] {what}: {len(ids)} instances replaced in {path}")
    return True


def rescore(d, manifest, baselines=True):
    cmd = ["python3", "score_predictions.py", "--predictions", f"{d}/seed0.jsonl", "--manifest", manifest, "--out", f"{d}/seed0_scored_full.jsonl"]
    if baselines and os.path.exists(f"{d}/baselines_seed0.jsonl"):
        cmd += ["--baselines", f"{d}/baselines_seed0.jsonl"]
    backup(f"{d}/seed0_scored_full.jsonl")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    print(f"  [ok] rescored {d}")


def main(models):
    for m in models:
        print(f"== {m}")
        for v in ["v4", "v5", "v6"]:
            man = {r["instance_id"]: r for r in jl(f"data/rendeq_{v}_merged/manifest.jsonl")}
            aff = {(i, x["index"]) for i, r in man.items() for x in r["renderings"] if bad(r["family"], x["style"])}
            r0 = {i for i, r in man.items() if bad(r["family"], r["renderings"][0]["style"])}
            anyaff = {i for i, _ in aff}
            fx = jl(f"results/fx_{v}_unch_{m}/seed0.jsonl") + jl(f"results/fx_{v}_fixed_{m}/seed0.jsonl")
            fxb = jl(f"results/fx_{v}_unch_{m}/baselines_r0.jsonl") + jl(f"results/fx_{v}_fixed_{m}/baselines_r0.jsonl")
            key = lambda r: (r["instance_id"], r["style_idx"])
            d = f"results/{v}_{m}_merged"
            if os.path.exists(d) and fx:
                replace_rows(f"{d}/seed0.jsonl", fx, key, aff, f"{v} main")
                if fxb:
                    replace_instances(f"{d}/baselines_seed0.jsonl", fxb, r0, f"{v} baselines")
                rescore(d, f"data/rendeq_{v}_merged/manifest.jsonl")
            fxa = jl(f"results/fx_aug_{v}_unch_{m}/seed0.jsonl") + jl(f"results/fx_aug_{v}_fixed_{m}/seed0.jsonl")
            d = f"results/{v}_aug_{m}_merged"
            if os.path.exists(d) and fxa:
                replace_instances(f"{d}/seed0.jsonl", fxa, r0, f"{v} mild pixel")
                rescore(d, f"data/rendeq_{v}_aug_merged/manifest.jsonl", baselines=False)
            for k in ["unch", "fixed"]:
                if fx:
                    p = f"results/a2_{v}_{k}_{m}/seed0.jsonl"
                    ids = {r["instance_id"] for r in jl(p)}
                    replace_rows(p, [r for r in fx if r["instance_id"] in ids], key, {a for a in aff if a[0] in ids}, f"{v} A2 {k}")
            fa3 = jl(f"results/fx_a3_{v}_{m}.jsonl")
            if fa3:
                replace_instances(f"results/a3_{v}_{m}.jsonl", fa3, anyaff, f"{v} A3")
            fs = jl(f"results/fx_saug_{v}_{m}/seed0.jsonl")
            d = f"results/a4_{v}_{m}"
            if os.path.exists(d) and fs:
                replace_instances(f"{d}/seed0.jsonl", fs, r0, f"{v} A4 strong")
                rescore(d, f"data/rendeq_{v}_strongaug/manifest.jsonl", baselines=False)
        man = {r["instance_id"]: r for r in jl("data/rendeq_real_anchor_v3/manifest.jsonl")}
        aff = {(i, x["index"]) for i, r in man.items() for x in r["renderings"] if bad(r["family"], x["style"])}
        r0 = {i for i, r in man.items() if bad(r["family"], r["renderings"][0]["style"])}
        d = f"results/r3_real_{m}"; f = f"results/fx_real_{m}"
        if os.path.exists(f"{d}/seed0.jsonl") and jl(f"{f}/seed0.jsonl"):
            replace_rows(f"{d}/seed0.jsonl", jl(f"{f}/seed0.jsonl"), lambda r: (r["instance_id"], r["style_idx"]), aff, "real main")
            if jl(f"{f}/baselines_r0.jsonl"):
                replace_instances(f"{d}/baselines_seed0.jsonl", jl(f"{f}/baselines_r0.jsonl"), r0, "real baselines")
            rescore(d, "data/rendeq_real_anchor_v3/manifest.jsonl")
            if jl(f"{f}/a3.jsonl"):
                replace_instances(f"results/a3_real_{m}.jsonl", jl(f"{f}/a3.jsonl"), {i for i, _ in aff}, "real A3")


if __name__ == "__main__":
    main(sys.argv[1:] or ["3b", "7b", "internvl", "m4"])
