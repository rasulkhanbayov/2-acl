#!/usr/bin/env python3
"""Red-flag m2 (2026-12-04): the out-of-style split, paired on the paper's own instances. CPU only.

The generator's out-of-style split holds a style region out of the render sets (held_out_styles) and
builds a test side from that region only (require_styles). Here the region is the dark theme
(theme = dark_background, about a quarter of the style space, honored by both backends).

Paired design: for each instantiation v (seed 0, 1, 2) the script replays build_dataset's random stream
with the answerability fixes on, which regenerates exactly the 350 instances of
data/rendeq_{v}_merged (same data, question and key; the script stops on any mismatch). Each instance
then gets two NEW sets of K = 8 distinct styles from separate random streams:
    oosin   theme != dark_background   (in-style side, the region held out)
    oosout  theme == dark_background   (out-of-style side, the region only)
Both sets are rendered with the current generator (tick-locator fix included) and the build stops on
any plotly -> matplotlib fallback. The original render sets are untouched.

Writes data/rendeq_{v}_oosin/ and data/rendeq_{v}_oosout/ (images/, manifest.jsonl, build_meta.json).
Run from the repository root with a Python that has plotly 5.24.1 + kaleido 0.2.1 installed at a path
without spaces (kaleido 0.2.1 cds into its own folder unquoted), e.g.
    <figenv>/bin/python build_oos_paired.py --v v4
"""
import argparse, copy, json, os, sys
import numpy as np
import rendeq_generator as G

REGION = {"theme": ["dark_background"]}
SEEDS = {"v4": 0, "v5": 1, "v6": 2}
N_PER_FAMILY, K = 50, 8


def in_region(s):
    return any(s[f] in lv for f, lv in REGION.items())


def draw_styles(rng, keep):
    """K pairwise-distinct styles that satisfy keep(), the same distinctness rule as sample_distinct_styles."""
    out, seen = [], set()
    for _ in range(20000):
        s = G.sample_style(rng)
        key = json.dumps(s, sort_keys=True, default=str)
        if keep(s) and key not in seen:
            seen.add(key); out.append(s)
            if len(out) == K:
                return out
    raise RuntimeError("could not draw K distinct styles")


def replay(seed):
    """build_dataset's loop with answerability fixes on and no rendering: yields the kept instances in order."""
    G.ANSWERABILITY_FIXES = True
    rng = np.random.default_rng(seed)
    for fam in G.PLOT_FAMILIES:
        for _ in range(N_PER_FAMILY):
            diff = G.Difficulty(n_series=int(rng.integers(3, 6)), n_points=int(rng.integers(5, 9)),
                                precision=int(rng.integers(0, 2)),
                                near_tie_gap=float(rng.choice([1.0, 2.0])) if rng.random() < 0.25 else None,
                                overlap=float(rng.uniform(0, 0.5)))
            inst = G.make_instance(rng, fam, diff, K=K)
            if G.self_check_instance(inst):
                continue
            yield inst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", required=True, choices=sorted(SEEDS))
    ap.add_argument("--check-only", action="store_true", help="replay and compare with the merged pool, render nothing")
    a = ap.parse_args()
    seed = SEEDS[a.v]
    merged = [json.loads(l) for l in open(f"data/rendeq_{a.v}_merged/manifest.jsonl")]
    insts = list(replay(seed))
    by_id = {r["instance_id"]: r for r in merged}          # merged lists unchanged instances first; match by id
    if sorted(i.instance_id for i in insts) != sorted(by_id) or len(insts) != len(merged):
        sys.exit(f"{a.v}: replayed instance ids differ from data/rendeq_{a.v}_merged; stopping")
    for inst in insts:
        r = by_id[inst.instance_id]; rec = G._instance_record(inst)
        if rec["question"]["text"] != r["question"]["text"] or rec["answer"]["value"] != r["answer"]["value"]:
            sys.exit(f"{a.v}: {inst.instance_id} question or key differs from the merged pool; stopping")
    print(f"{a.v}: replay reproduces all {len(insts)} instances of the merged pool (ids, questions, keys)")
    if a.check_only:
        return

    for split, tag, keep in (("oos_in_style", "oosin", lambda s: not in_region(s)),
                             ("oos_out_of_style", "oosout", in_region)):
        out = f"data/rendeq_{a.v}_{tag}"; img = os.path.join(out, "images"); os.makedirs(img, exist_ok=True)
        man = os.path.join(out, "manifest.jsonl")
        done = set()
        if os.path.exists(man):                                   # resumable
            done = {json.loads(l)["instance_id"] for l in open(man)}
        with open(man, "a", encoding="utf-8") as fh:
            for idx, inst in enumerate(insts):
                if inst.instance_id in done:
                    continue
                rng = np.random.default_rng([seed, 2030, 1 if tag == "oosin" else 2, idx])
                new = copy.deepcopy(inst); new.styles = draw_styles(rng, keep); new.images = []
                G.render_instance(new, img, prefix="")
                bad = [s for s in new.styles if s.get("library_fallback_from") or s.get("render_error")]
                if bad:
                    sys.exit(f"{new.instance_id}: {len(bad)} render(s) fell back or failed ({bad[0]}); fix plotly/kaleido first")
                rec = G._instance_record(new); rec["split"] = split; rec["image_dir"] = img
                fh.write(json.dumps(rec, default=str) + "\n"); fh.flush()
        rows = [json.loads(l) for l in open(man)]
        assert [r["instance_id"] for r in rows] == [i.instance_id for i in insts], f"{man}: order or count wrong"
        assert all(keep(x["style"]) for r in rows for x in r["renderings"]), f"{man}: a style left its region"
        assert all(os.path.exists(os.path.join(img, x["image"])) for r in rows for x in r["renderings"]), f"{man}: missing image"
        json.dump(dict(split=split, source=f"data/rendeq_{a.v}_merged", seed=seed, region=REGION,
                       side="held out" if tag == "oosin" else "required", K=K, n=len(rows),
                       answerability_fixes=True, style_seed=[seed, 2030, 1 if tag == "oosin" else 2, "instance index"],
                       style_space=G.STYLE_SPACE), open(os.path.join(out, "build_meta.json"), "w"), indent=1, default=str)
        print(f"{a.v} {tag}: {len(rows)} instances, {sum(len(r['renderings']) for r in rows)} images -> {out}")


if __name__ == "__main__":
    main()
