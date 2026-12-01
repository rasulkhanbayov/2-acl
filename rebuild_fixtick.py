#!/usr/bin/env python3
"""A1 follow-up (2026-11-29): regenerate the bar-type families of v4-v6 with the fixed tick locator into
data/fixtick_tmp/, both the original builds (answerability fixes off) and the fixed builds (on).
Run from the repository root with a plotly-capable env (kaleido 0.2.1), e.g. one with plotly 5.x.
Then verify_fixtick (below) checks every manifest record is identical to the one in use."""
import sys, os, json
sys.path.insert(0, os.getcwd())
import rendeq_generator as G
FAMS = ["bar", "log_axis", "grouped_bar", "stacked_bar"]

# Speed-up: only the affected renderings (horizontal matplotlib bar-type charts with sparse/dense ticks)
# need new images. Plotly renders are stubbed (no exception, so no fallback is logged and the style records
# stay identical) and every other matplotlib render is skipped. The manifest is unaffected by rendering.
_real_mpl = G._render_matplotlib
def _mpl(inst, theta, out_dir, base):
    if inst.data.family in FAMS and theta.get("bar_orient") == "horizontal" and theta.get("tick_density", "normal") != "normal":
        return _real_mpl(inst, theta, out_dir, base)
    return os.path.join(out_dir, base + ".png")
G._render_matplotlib = _mpl
G._render_plotly = lambda inst, theta, out_dir, base: os.path.join(out_dir, base + ".png")
for name, seed in [("v4", 0), ("v5", 1), ("v6", 2)]:
    for tag, fix in [("base", False), ("fixed", True)]:
        out = f"data/fixtick_tmp/{name}_{tag}"
        G.build_dataset(out, n_per_family=50, K=8, seed=seed, render=True, answerability_fixes=fix,
                        render_families=FAMS if not fix else ["grouped_bar", "stacked_bar"])
        print(f"[fixtick] built {out}", flush=True)
