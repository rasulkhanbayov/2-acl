#!/usr/bin/env python3
"""Figures for the paper, drawn at their printed size.

ACL two-column layout: \\textwidth = 455.24pt = 6.30in, \\columnwidth = 219.08pt = 3.03in. Every figure is
created at the width it is included at (scale 1.0), so the font sizes set here are the printed sizes
(6.5-8pt). House style follows figures4papers (sans font, top/right spines off, frameless legends).
No code is copied from that repository.

Every plotted number is read from ../analysis/recompute_merged.json (recompute_merged.py on the merged bf16
pools), ../analysis/b6q_tables.json (P(True) with the question shown) or, for per-instance panels, rebuilt
by fig_data.py with the same rules. Nothing is transcribed by hand. Model colours were validated with the
dataviz palette validator, and each model also has its own marker.
The coupling figure for Definition 2 is made by make_fig_coupling.py.

Usage:  python make_figures.py 2>/dev/null
With matplotlib 3.10.9 and the Nimbus Sans font this reproduces the paper's figure files pixel for pixel.
"""
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from fig_data import MODELS as ALL_MODELS, MSHORT, MCOLOR, MMARK, load_instances

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "analysis", "recompute_merged.json")))
MODELS = [m for m in ALL_MODELS if m in R["meta"]["models"]]
# B6 in the paper is P(True) with the question shown (audit A3, R27), not the stored question-less prompt.
B6Q = json.load(open(os.path.join(HERE, "..", "analysis", "b6q_tables.json")))
for _m in MODELS:
    R["A"][_m]["B6"] = {"auroc": B6Q[_m]["b6q1"], "d": B6Q[_m]["d_q1"]}

TEXTW, COLW = 6.30, 3.03            # inches, ACL \textwidth and \columnwidth
INK, GRID, RED1, RED2, REDS = "#272727", "#767676", "#F6CFCB", "#E9A6A1", "#B64342"
BLUE = "#2E6DB4"


def style():
    plt.rcParams.update({
        "font.family": ["Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.6,
        "legend.frameon": False, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote", name)


def err(t, sign=1, scale=1.0):
    """(point, lo, hi, ...) -> point and asymmetric error, optionally negated and scaled."""
    p, lo, hi = sign * t[0] * scale, sign * t[1] * scale, sign * t[2] * scale
    lo, hi = min(lo, hi), max(lo, hi)
    return p, [[p - lo], [hi - p]]


def sig(t):
    return t[1] > 0 or t[2] < 0


EB = dict(ecolor=INK, elinewidth=0.6, capsize=1.5, capthick=0.6)


# ---------------------------------------------------------------------------- Figure 2 (main text)
def fig1():
    """(a) RM - SC accuracy, (b) REA - B3 AUROC, (c) AUROC change when a factor is held fixed."""
    style()
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 1.95), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    y = np.arange(len(MODELS))[::-1]
    for ax, (key, src, scale, xlab, title) in zip(axes[:2], [
            ("rm_minus_sc", "B", 100, "accuracy gain (points)", "(a) RM $-$ SC, accuracy"),
            ("B3", "A", 1, "AUROC gain", "(b) REA $-$ B3, detection")]):
        for i, m in enumerate(MODELS):
            d = R["B"][m][key] if src == "B" else R["A"][m][key]["d"]
            p, e = err(d, scale=scale)
            ax.barh(y[i], p, height=0.62, color=MCOLOR[m], edgecolor="black", linewidth=0.5,
                    alpha=1.0 if sig(d) else 0.4, xerr=e, error_kw=EB)
        ax.axvline(0, color=GRID, linewidth=0.6, linestyle="--")
        ax.set_yticks(y); ax.set_yticklabels([MSHORT[m] for m in MODELS])
        ax.set_xlabel(xlab); ax.set_title(title, loc="left", fontweight="bold")
    axes[0].set_xlim(0, 10); axes[1].set_xlim(-0.02, 0.32)

    ax = axes[2]
    groups = [("bar_labels", "value labels"), ("library", "plotting library")]
    yy, labels, ypos = [], [], 0.0
    for fk, gname in groups:
        top = -ypos
        for m in MODELS:
            o = R["S"][fk][m]
            p, e = err(o["d_auroc"], sign=-1)           # fixed minus varied: negative means fixing it lowers AUROC
            ax.barh(-ypos, p, height=0.62, color=MCOLOR[m], edgecolor="black", linewidth=0.5,
                    alpha=1.0 if sig(o["d_auroc"]) else 0.4, xerr=e, error_kw=EB)
            yy.append(-ypos); labels.append(MSHORT[m]); ypos += 1
        ax.text(-0.122, top + 0.42, gname, ha="left", va="bottom", fontsize=7, fontweight="bold")
        ypos += 1.1
    ax.axvline(0, color=GRID, linewidth=0.6, linestyle="--")
    ax.set_yticks(yy); ax.set_yticklabels(labels)
    ax.set_xlim(-0.125, 0.075); ax.set_ylim(-ypos + 1.6, 1.25)
    ax.set_xlabel("AUROC change when held fixed")
    ax.set_title("(c) holding one factor fixed", loc="left", fontweight="bold")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, "fig1_results")


# ---------------------------------------------------------------------------- appendix figures
def fig_pitfall():
    """(a) categorical instances binned by REA and share of correct renderings, (b) REA - B1 under both targets."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.35), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    cnt = defaultdict(int); rmc = defaultdict(int); above = 0
    for m in MODELS:
        for r in load_instances(m):
            if r["at"] != "categorical":
                continue
            k = (round(r["rea"] * 8) / 8, round(r["single"] * 8) / 8)
            cnt[k] += 1; rmc[k] += r["z"]; above += r["single"] > r["rea"] + 1e-9
    print("  pitfall: categorical instances with share-correct above agreement:", above)
    size = lambda n: 2 + 3.2 * np.sqrt(n)
    ax.axvspan(0, 0.5, color=RED1, alpha=0.5, linewidth=0, zorder=0)
    ax.axhline(0.5, color=GRID, linewidth=0.5, linestyle=":")
    ax.plot([0, 1.05], [0, 1.05], color=INK, linewidth=0.7, linestyle="--", zorder=1)
    keys = sorted(cnt)
    xs = np.array([k[0] for k in keys]); ys = np.array([k[1] for k in keys])
    nn = np.array([cnt[k] for k in keys]); frac = np.array([rmc[k] / cnt[k] for k in keys])
    sc = ax.scatter(xs, ys, s=size(nn), c=frac, cmap="RdBu", vmin=0, vmax=1, edgecolor="black", linewidth=0.3, zorder=3)
    ax.text(0.02, 0.98, "agreement $\\leq 0.5$ is a negative\nunder the majority target", transform=ax.transAxes,
            va="top", fontsize=6.5, color=REDS)
    ax.text(0.12, 0.79, "instances", fontsize=6, va="center")
    for n0, yk in [(10, 0.72), (100, 0.645), (1000, 0.55)]:
        ax.scatter([0.15], [yk], s=size(n0), facecolor="white", edgecolor="black", linewidth=0.3, zorder=4)
        ax.text(0.21, yk, f"{n0}", va="center", fontsize=6)
    ax.set_xlim(0.08, 1.04); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("agreement REA (categorical instances)")
    ax.set_ylabel("share of renderings correct")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("share with RM correct", fontsize=7); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=6)
    ax.set_title("(a) the majority target is capped by agreement", loc="left", fontweight="bold")

    ax = axes[1]
    x = np.arange(len(MODELS)); w = 0.38
    handles_b = []                          # legend swatches drawn at full opacity
    for j, (lab, col, hatch, get) in enumerate([
            ("majority-of-renderings target", RED2, "////", lambda m: R["K"][m]["d_single"]),
            ("RM correctness (ours)", BLUE, "", lambda m: R["A"][m]["B1"]["d"])]):
        vals = [get(m) for m in MODELS]
        for xi, v in zip(x, vals):          # faded = interval includes zero, as in Figure 2
            ax.bar(xi + (j - 0.5) * w, v[0], width=w, color=col, edgecolor="black", linewidth=0.5, hatch=hatch,
                   alpha=1.0 if sig(v) else 0.4, yerr=[[v[0] - v[1]], [v[2] - v[0]]], error_kw=EB)
        handles_b.append(plt.Rectangle((0, 0), 1, 1, facecolor=col, edgecolor="black", linewidth=0.5,
                                       hatch=hatch, label=lab))
    ax.axhline(0, color=INK, linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels([MSHORT[m] for m in MODELS])
    ax.set_ylabel("AUROC difference, REA $-$ B1")
    ax.legend(handles=handles_b, loc="upper left", fontsize=6.5)
    ax.set_ylim(-0.1, 0.13)
    ax.set_title("(b) the target changes the verdict", loc="left", fontweight="bold")
    fig.tight_layout(pad=0.3, w_pad=1.2)
    save(fig, "figA_pitfall")


def fig_forest():
    """REA minus each baseline, AUROC against RM correctness, with 95% intervals."""
    style()
    sigs = [("B1", "B1 token log-prob"), ("B6", "B6 P(True)"), ("B3", "B3 self-consistency"),
            ("SE", "semantic entropy"), ("B5", "B5 prompt ensemble"), ("B4", "B4 rephrasing"), ("B2", "B2 verbalized")]
    fig, ax = plt.subplots(figsize=(COLW, 3.0))
    base = np.arange(len(sigs))[::-1] * 1.0
    offs = np.linspace(0.3, -0.3, len(MODELS))
    for mi, m in enumerate(MODELS):
        for i, (k, _) in enumerate(sigs):
            d = R["A"][m][k]["d"]
            p, e = err(d)
            ax.errorbar(p, base[i] + offs[mi], xerr=e, fmt=MMARK[m], color=MCOLOR[m], markersize=3.2,
                        markerfacecolor=MCOLOR[m] if sig(d) else "white", markeredgewidth=0.7, elinewidth=0.7, capsize=1.2)
    ax.axvline(0, color=INK, linewidth=0.6, linestyle="--")
    ax.axhspan(base[0] - 0.5, base[0] + 0.5, color=RED1, alpha=0.45, linewidth=0, zorder=0)
    ax.set_yticks(base); ax.set_yticklabels([lab for _, lab in sigs])
    ax.set_xlabel("AUROC difference, REA $-$ baseline")
    handles = [Line2D([], [], marker=MMARK[m], linestyle="", color=MCOLOR[m], markersize=3.5) for m in MODELS]
    handles.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK, markersize=3.5))
    ax.legend(handles, [MSHORT[m] for m in MODELS] + ["CI incl. 0"], loc="lower center", bbox_to_anchor=(0.42, 1.0),
              ncols=3, fontsize=6.5, columnspacing=0.8, handletextpad=0.2)
    fig.tight_layout(pad=0.3)
    save(fig, "figB_forest")


def fig_tau():
    """REA - B1 at each numeric tolerance, points dodged by model with 95% intervals."""
    style()
    fig, ax = plt.subplots(figsize=(COLW, 2.3))
    taus = ["0.01", "0.02", "0.05", "0.1"]
    xx = np.arange(len(taus)); offs = np.linspace(-0.24, 0.24, len(MODELS))
    for mi, m in enumerate(MODELS):
        d = [R["I"][m][t]["d"] for t in taus]
        xs = xx + offs[mi]
        ax.plot(xs, [v[0] for v in d], color=MCOLOR[m], linewidth=0.6, alpha=0.6)
        for xv, v in zip(xs, d):
            ax.errorbar(xv, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=MMARK[m], color=MCOLOR[m], markersize=3.0,
                        markerfacecolor=MCOLOR[m] if sig(v) else "white", markeredgewidth=0.7, elinewidth=0.7, capsize=1.0)
    ax.axhline(0, color=INK, linewidth=0.6, linestyle="--")
    ax.set_xticks(xx); ax.set_xticklabels(["1%", "2%", "5%", "10%"])
    ax.set_xlabel("numeric tolerance $\\tau$ (levels evenly spaced)"); ax.set_ylabel("AUROC difference, REA $-$ B1")
    handles = [Line2D([], [], marker=MMARK[m], linestyle="-", linewidth=0.6, color=MCOLOR[m], markersize=3.2) for m in MODELS]
    ax.legend(handles, [MSHORT[m] for m in MODELS], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=5,
              fontsize=6.5, columnspacing=0.8, handletextpad=0.3, handlelength=1.4)
    fig.tight_layout(pad=0.3)
    save(fig, "figF_tau")


if __name__ == "__main__":
    fig1()
    fig_pitfall()
    fig_forest()
    fig_tau()
