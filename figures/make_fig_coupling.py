#!/usr/bin/env python3
"""Figure for Definition def:coupling (appendix, label fig:coupling): measured distribution of
agreement for correct-mode (Z=1) and wrong-mode (Z=0) categorical instances, per model.
Wrong-mode bars are split into concentrated (L-hat = 1, every wrong rendering gives the same
answer) and diffuse errors. Bars are normalized within each class, Z=1 drawn up, Z=0 drawn down.

Replaces the earlier TikZ schematic "Why diffuseness sets the threshold" (method/theory audit,
2026-11-27). CPU only. Reads scored predictions from results/.

Usage (from anywhere):
    python3 make_fig_coupling.py                 # post-rerun merged pools results/{ds}_{model}_merged (default)
    python3 make_fig_coupling.py --suffix ""       # pre-rerun pools results/{v4,v5,v6}_{model}
Palette validated with the dataviz validator (light surface, all pairs): #3775BA, #B64342, #DE8A82.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))   # repository root
sys.path.insert(0, ROOT)
from rendereq_metrics import auroc         # noqa: E402
sys.path.insert(0, HERE)
from fig_data import MODELS, MLABEL, load_instances  # noqa: E402
C_OK, C_CONC, C_DIFF, INK = "#3775BA", "#B64342", "#DE8A82", "#272727"


def style():
    """Drawn at printed size (ACL \\textwidth = 6.30in), so these are the printed font sizes."""
    plt.rcParams.update({
        "font.family": ["Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.6, "legend.frameon": False,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.color": "white", "hatch.linewidth": 0.6,
    })


def load(model, suffix):
    """(REA, Z, concentrated?) for categorical instances, case-folded (fig_data.py)."""
    return [(r["rea"], r["z"], None if r["z"] else bool(np.isclose(r["L"], 1.0)))
            for r in load_instances(model, suffix) if r["at"] == "categorical"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_merged", help="results directory suffix, e.g. _merged")
    args = ap.parse_args()
    style()
    fig, axes = plt.subplots(1, len(MODELS), figsize=(6.30, 1.95), sharey=True)
    centers = np.arange(1, 9) / 8.0
    w = 0.1
    for ax, m in zip(axes, MODELS):
        rows = load(m, args.suffix)
        k = lambda rea: int(np.clip(round(rea * 8), 1, 8)) - 1
        ok = np.zeros(8); conc = np.zeros(8); diff = np.zeros(8)
        for rea, z, c in rows:
            (ok if z else (conc if c else diff))[k(rea)] += 1
        n1, n0 = ok.sum(), conc.sum() + diff.sum()
        ax.bar(centers, ok / n1, width=w, color=C_OK, edgecolor="white", linewidth=0.4)
        ax.bar(centers, -conc / n0, width=w, color=C_CONC, edgecolor="white", linewidth=0.4, hatch="//////")
        ax.bar(centers, -diff / n0, bottom=-conc / n0, width=w, color=C_DIFF, edgecolor="white", linewidth=0.4)
        ax.axhline(0, color=INK, lw=0.6)
        a = auroc([r[0] for r in rows], [r[1] for r in rows])
        ax.set_title(MLABEL[m])
        ax.text(0.03, 0.97, f"AUROC {a:.2f}\n$n$ = {int(n1)} / {int(n0)}", transform=ax.transAxes,
                va="top", ha="left", fontsize=6, color=INK)
        ax.set_xlim(0.0, 1.06)
        ax.set_xticks([0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("agreement REA")
        print(f"{m}: n correct-mode {int(n1)}, wrong-mode {int(n0)} (concentrated {int(conc.sum())}), "
              f"categorical AUROC {a:.3f}, share of wrong-mode at REA>=0.75 that is concentrated "
              f"{conc[5:].sum() / max(conc[5:].sum() + diff[5:].sum(), 1):.2f}")
    lim = max(abs(v) for ax in axes for v in ax.get_ylim())
    for ax in axes:
        ax.set_ylim(-lim, lim)
    # Symmetric ticks every 0.25, labelled with their exact absolute value (an earlier version printed
    # 0.75 and 0.25 as "0.8" and "0.2" through one-decimal rounding).
    ticks = np.arange(-np.floor(lim / 0.25) * 0.25, lim + 1e-9, 0.25)
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels([f"{abs(t):g}" for t in ticks])
    axes[0].set_ylim(-lim, lim)
    axes[0].set_ylabel("share within class")
    handles = [plt.Rectangle((0, 0), 1, 1, color=C_OK),
               plt.Rectangle((0, 0), 1, 1, facecolor=C_CONC, hatch="///", edgecolor="white"),
               plt.Rectangle((0, 0), 1, 1, color=C_DIFF)]
    fig.legend(handles, ["correct mode, $Z{=}1$ (up)", "wrong mode, concentrated $\\hat L{=}1$ (down)",
                         "wrong mode, diffuse $\\hat L{>}1$ (down)"],
               loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.09, 1, 1), pad=0.3, w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"figG_coupling.{ext}"), dpi=300)
    print("wrote figG_coupling")


if __name__ == "__main__":
    main()
