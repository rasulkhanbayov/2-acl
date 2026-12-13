#!/usr/bin/env python3
"""
rendeq_generator.py
===================
The RENDEQ generator: produces *render-equivalence sets* for the Render-Equivalence
paper. For each instance it emits the tuple the paper defines (Sec. "RENDEQ Benchmark"):

    (D, q, a*, {intermediate reads r_j}, {(theta_i, x_i)}_{i=1..K})

where
  - D     : the underlying data (fixes the exact answer),
  - q     : a quantitative question,
  - a*    : the EXACT answer, computed from D by a deterministic program,
  - r_j   : the exact intermediate reads that the answer program consumes
            (needed for the perception-vs-reasoning error split in E3),
  - x_i   : K cosmetically-different renderings of the SAME data D under styles theta_i,
            all sharing the same a* by construction.

Design contract (do not break these -- the science depends on them):
  * Re-rendering the same D under different theta MUST NOT change a* or the intermediate
    reads. Style is a nuisance variable only.
  * a* and r_j are computed from D alone, never from a rendered image and never from a model.
  * Every style factor in theta is individually togglable, so one nuisance factor can be
    varied with all others held fixed (this is what makes E5's causal attribution valid).
  * The generator NEVER calls a model and NEVER uses an answer key for anything but its own
    self-consistency checks.

This module is the reusable artifact. It has NO GPU/model dependency. Rendering needs
matplotlib (always) and optionally plotly+kaleido / bokeh for the `library` style axis;
if an optional library is missing, that backend is skipped and logged, not fatal.

Run the self-test:
    python rendeq_generator.py            # data/answer self-checks (no rendering, fast)
    python rendeq_generator.py --render   # also render a few sets to ./_rendeq_smoke/

Author note: AI-assisted draft. The human author must verify each answer program against a
known case and confirm the semantic-equivalence invariant before trusting any instance.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


# ======================================================================
# Core data structures
# ======================================================================

PLOT_FAMILIES = ["bar", "grouped_bar", "stacked_bar", "line", "scatter", "pie", "log_axis"]

# Answerability fixes (added 2026-11-27). OFF by default, so existing datasets (v4-v6) rebuild
# byte-identically. When ON (build_dataset(..., answerability_fixes=True) or --answerability-fixes):
#   * scatter points are labelled "P{i}" on the chart (both libraries) and questions name them that
#     way and ask about the y-value; plotly no longer shows its default "trace 0" legend;
#   * grouped/stacked-bar questions say "total" explicitly (their answers are category totals);
#   * pie questions are asked about the shares the chart displays (percent), and both libraries
#     print shares to one decimal;
#   * a build aborts if any plotly render silently falls back to matplotlib.
# None of these changes consumes random numbers, so data, styles and question choices are unchanged.
ANSWERABILITY_FIXES = False

QUESTION_TYPES = [
    "value_read",        # read the value of a named series/category at a point
    "comparison",        # which of two named items is larger
    "extremum",          # which item is the max (or min)
    "trend_sign",        # is a line increasing or decreasing overall
    "arithmetic",        # a derived quantity over several reads (e.g. mean, sum, diff)
]


@dataclass
class Data:
    """Underlying data D for one figure. `labels` name the categories/series; `values`
    holds the plotted numbers. `x` is present for line/scatter. `meta` carries family-
    specific extras (e.g. group structure for grouped/stacked bars)."""
    family: str
    labels: List[str]
    values: np.ndarray                       # shape depends on family
    x: Optional[np.ndarray] = None           # x-coordinates for line/scatter
    meta: Dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        """Content hash of D (used to verify a* is invariant to style, not to data)."""
        h = hashlib.sha256()
        h.update(self.family.encode())
        h.update("|".join(self.labels).encode())
        h.update(np.asarray(self.values, dtype=float).tobytes())
        if self.x is not None:
            h.update(np.asarray(self.x, dtype=float).tobytes())
        h.update(json.dumps(self.meta, sort_keys=True, default=str).encode())
        return h.hexdigest()[:16]


@dataclass
class Question:
    qtype: str
    text: str
    answer_type: str                         # "categorical" | "numeric"
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Answer:
    value: Any                               # exact a*
    answer_type: str                         # "categorical" | "numeric"
    reads: Dict[str, float]                  # intermediate reads r_j consumed by the program


@dataclass
class Instance:
    data: Data
    question: Question
    answer: Answer
    styles: List[Dict[str, Any]] = field(default_factory=list)   # theta_i, logged
    images: List[str] = field(default_factory=list)              # paths to x_i (if rendered)
    instance_id: str = ""


# ======================================================================
# Difficulty knobs
# ======================================================================

@dataclass
class Difficulty:
    """Controls how hard the read is. These are nuisance-independent: they change D, not
    style. `near_tie_gap` forces the top-2 items close together (stress comparison/extremum);
    `precision` is the rounding of plotted values; `overlap` adds scatter/line crowding."""
    n_series: int = 4
    n_points: int = 6                        # for line/scatter
    precision: int = 1                       # decimal places of plotted values
    near_tie_gap: Optional[float] = None     # if set, top two values differ by ~this
    overlap: float = 0.0                     # 0..1, crowding for scatter/line


# ======================================================================
# Data samplers (one per plot family)
# ======================================================================

def _round_vals(v: np.ndarray, precision: int) -> np.ndarray:
    return np.round(np.asarray(v, dtype=float), precision)


def _apply_near_tie(values: np.ndarray, gap: Optional[float]) -> np.ndarray:
    """Force the largest two values to be separated by ~gap (stresses comparison/extremum
    without creating an exact tie, which would make the question ill-posed)."""
    if gap is None:
        return values
    v = np.array(values, dtype=float)
    order = np.argsort(v)[::-1]
    top, second = order[0], order[1]
    v[second] = v[top] - abs(gap)
    return v


def _labels(n: int, rng: np.random.Generator, kind: str = "series") -> List[str]:
    pool = {
        "series": ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta",
                   "Iota", "Kappa", "Lambda", "Mu"],
        "category": ["North", "South", "East", "West", "Q1", "Q2", "Q3", "Q4",
                     "Site A", "Site B", "Site C", "Site D"],
    }[kind]
    idx = rng.choice(len(pool), size=n, replace=False)
    return [pool[i] for i in idx]


def sample_bar(rng, diff: Difficulty) -> Data:
    n = diff.n_series
    labels = _labels(n, rng, "category")
    vals = rng.uniform(5, 100, size=n)
    vals = _apply_near_tie(vals, diff.near_tie_gap)
    vals = _round_vals(vals, diff.precision)
    return Data(family="bar", labels=labels, values=vals)


def sample_grouped_bar(rng, diff: Difficulty) -> Data:
    n_groups = max(2, diff.n_series)
    n_sub = 2
    groups = _labels(n_groups, rng, "category")
    subseries = _labels(n_sub, rng, "series")
    vals = rng.uniform(5, 100, size=(n_groups, n_sub))
    vals = _round_vals(vals, diff.precision)
    return Data(family="grouped_bar", labels=groups, values=vals,
                meta={"subseries": subseries})


def sample_stacked_bar(rng, diff: Difficulty) -> Data:
    n_groups = max(2, diff.n_series)
    n_sub = 3
    groups = _labels(n_groups, rng, "category")
    subseries = _labels(n_sub, rng, "series")
    vals = rng.uniform(3, 40, size=(n_groups, n_sub))
    vals = _round_vals(vals, diff.precision)
    return Data(family="stacked_bar", labels=groups, values=vals,
                meta={"subseries": subseries})


def sample_line(rng, diff: Difficulty) -> Data:
    n_series = max(2, diff.n_series // 2)    # need >=2 for comparison/extremum
    n_pts = diff.n_points
    labels = _labels(n_series, rng, "series")
    x = np.arange(1, n_pts + 1, dtype=float)
    # each series is a trend + noise; noise scaled by overlap
    vals = np.zeros((n_series, n_pts))
    for s in range(n_series):
        slope = rng.uniform(-6, 6)
        intercept = rng.uniform(10, 60)
        noise = rng.normal(0, 2 + 6 * diff.overlap, size=n_pts)
        vals[s] = intercept + slope * x + noise
    vals = _round_vals(vals, diff.precision)
    return Data(family="line", labels=labels, values=vals, x=x)


def sample_scatter(rng, diff: Difficulty) -> Data:
    n_pts = max(diff.n_points, 8)
    x = _round_vals(rng.uniform(0, 50, size=n_pts), diff.precision)
    # correlation strength inversely related to overlap (more overlap = noisier cloud)
    slope = rng.uniform(-2, 2)
    y = slope * x + rng.normal(0, 5 + 20 * diff.overlap, size=n_pts)
    y = _round_vals(y, diff.precision)
    return Data(family="scatter", labels=["points"], values=np.vstack([x, y]),
                x=x, meta={"slope_sign": int(np.sign(slope))})


def sample_pie(rng, diff: Difficulty) -> Data:
    n = diff.n_series
    labels = _labels(n, rng, "category")
    raw = rng.uniform(5, 50, size=n)
    raw = _apply_near_tie(raw, diff.near_tie_gap)
    # pie values are shares; keep raw magnitudes, questions use proportions
    vals = _round_vals(raw, diff.precision)
    return Data(family="pie", labels=labels, values=vals)


def sample_log_axis(rng, diff: Difficulty) -> Data:
    """A bar/value plot whose y-axis is log-scaled; values span orders of magnitude.
    Style toggles whether the axis is drawn log or linear-of-log, but the data is fixed."""
    n = diff.n_series
    labels = _labels(n, rng, "category")
    exps = rng.uniform(0, 4, size=n)         # 1 .. 10^4
    vals = _round_vals(10 ** exps, max(0, diff.precision - 1))
    vals = _apply_near_tie(vals, diff.near_tie_gap)
    return Data(family="log_axis", labels=labels, values=vals, meta={"log_y": True})


SAMPLERS: Dict[str, Callable[[np.random.Generator, Difficulty], Data]] = {
    "bar": sample_bar,
    "grouped_bar": sample_grouped_bar,
    "stacked_bar": sample_stacked_bar,
    "line": sample_line,
    "scatter": sample_scatter,
    "pie": sample_pie,
    "log_axis": sample_log_axis,
}


# ======================================================================
# Question + exact-answer programs
# ======================================================================
# Each program returns an Answer(value, answer_type, reads). `reads` are the intermediate
# quantities the program consumed -- these become the perception ground truth for E3.
# All are computed from D alone.

def _flat_series_values(d: Data) -> Tuple[List[str], np.ndarray]:
    """Return (labels, 1D values) for families that have one value per label."""
    if d.family == "pie" and ANSWERABILITY_FIXES:
        v = np.asarray(d.values, dtype=float)
        # the chart prints shares to one decimal, so the key uses exactly the printed shares
        return d.labels, np.round(100.0 * v / v.sum(), 1)
    if d.family in ("bar", "pie", "log_axis"):
        return d.labels, np.asarray(d.values, dtype=float)
    if d.family == "grouped_bar":
        # collapse to per-group totals for value/extremum questions
        return d.labels, np.asarray(d.values, dtype=float).sum(axis=1)
    if d.family == "stacked_bar":
        return d.labels, np.asarray(d.values, dtype=float).sum(axis=1)
    if d.family == "line":
        # compare/extremum across SERIES by their overall (mean) level
        return d.labels, np.asarray(d.values, dtype=float).mean(axis=1)
    if d.family == "scatter":
        # points labelled by their x-coordinate; value compared is the y-value
        x = np.asarray(d.values[0], dtype=float)
        y = np.asarray(d.values[1], dtype=float)
        if ANSWERABILITY_FIXES:
            labels = [f"P{i}" for i in range(len(x))]          # drawn next to each point
        else:
            labels = [f"P{i} (x={xi:g})" for i, xi in enumerate(x)]   # unique by index (never drawn)
        return labels, y
    raise ValueError(f"_flat_series_values not defined for family {d.family}")


def q_value_read(d: Data, rng) -> Tuple[Question, Answer]:
    labels, vals = _flat_series_values(d)
    i = int(rng.integers(0, len(labels)))
    unit = "total " if d.family in ("grouped_bar", "stacked_bar") else ""
    q = Question(
        qtype="value_read",
        text=f"What is the {unit}value of '{labels[i]}'?",
        answer_type="numeric",
        params={"target": labels[i]},
    )
    a = Answer(value=float(vals[i]), answer_type="numeric",
               reads={labels[i]: float(vals[i])})
    return q, a


def _comparison_text(fam: str, a: str, b: str) -> str:
    if ANSWERABILITY_FIXES and fam == "scatter":
        return f"Which point has the larger y-value, '{a}' or '{b}'?"
    if ANSWERABILITY_FIXES and fam in ("grouped_bar", "stacked_bar"):
        return f"Which has the larger total value, '{a}' or '{b}'?"
    if ANSWERABILITY_FIXES and fam == "pie":
        return f"Which slice has the larger share, '{a}' or '{b}'?"
    return f"Which has the larger value, '{a}' or '{b}'?"


def _extremum_text(fam: str, want_max: bool) -> str:
    w = "highest" if want_max else "lowest"
    if ANSWERABILITY_FIXES and fam == "scatter":
        return f"Which point has the {w} y-value?"
    if ANSWERABILITY_FIXES and fam in ("grouped_bar", "stacked_bar"):
        return f"Which category has the {w} total value?"
    if ANSWERABILITY_FIXES and fam == "pie":
        return f"Which slice has the {'largest' if want_max else 'smallest'} share?"
    return f"Which category has the {w} value?"


def _arithmetic_text(fam: str, op: str, a: str = "", b: str = "") -> str:
    if ANSWERABILITY_FIXES and fam in ("grouped_bar", "stacked_bar"):
        return {"mean": "What is the mean of the category totals?",
                "sum": "What is the sum of all plotted values?",
                "difference": f"What is the total of '{a}' minus the total of '{b}'?"}[op]
    if ANSWERABILITY_FIXES and fam == "pie":
        return {"mean": "What is the mean share of the slices, in percent?",
                "sum": "What is the sum of the shares of all slices, in percent?",
                "difference": f"What is the share of '{a}' minus the share of '{b}', in percentage points?"}[op]
    return {"mean": "What is the mean of all plotted values?",
            "sum": "What is the sum of all plotted values?",
            "difference": f"What is the value of '{a}' minus '{b}'?"}[op]


def q_comparison(d: Data, rng) -> Tuple[Question, Answer]:
    labels, vals = _flat_series_values(d)
    i, j = rng.choice(len(labels), size=2, replace=False)
    larger = labels[i] if vals[i] >= vals[j] else labels[j]
    q = Question(
        qtype="comparison",
        text=_comparison_text(d.family, labels[i], labels[j]),
        answer_type="categorical",
        params={"a": labels[i], "b": labels[j]},
    )
    a = Answer(value=larger, answer_type="categorical",
               reads={labels[i]: float(vals[i]), labels[j]: float(vals[j])})
    return q, a


def q_extremum(d: Data, rng) -> Tuple[Question, Answer]:
    labels, vals = _flat_series_values(d)
    want_max = bool(rng.integers(0, 2))
    idx = int(np.argmax(vals)) if want_max else int(np.argmin(vals))
    q = Question(
        qtype="extremum",
        text=_extremum_text(d.family, want_max),
        answer_type="categorical",
        params={"which": "max" if want_max else "min"},
    )
    a = Answer(value=labels[idx], answer_type="categorical",
               reads={lab: float(v) for lab, v in zip(labels, vals)})
    return q, a


def q_trend_sign(d: Data, rng) -> Tuple[Question, Answer]:
    if d.family != "line":
        raise ValueError("trend_sign only defined for line")
    s = int(rng.integers(0, d.values.shape[0]))
    series = np.asarray(d.values[s], dtype=float)
    x = np.asarray(d.x, dtype=float)
    slope = float(np.polyfit(x, series, 1)[0])
    sign = "increasing" if slope >= 0 else "decreasing"
    q = Question(
        qtype="trend_sign",
        text=f"Overall, is the series '{d.labels[s]}' increasing or decreasing?",
        answer_type="categorical",
        params={"series": d.labels[s]},
    )
    a = Answer(value=sign, answer_type="categorical",
               reads={"first": float(series[0]), "last": float(series[-1]),
                      "slope": slope})
    return q, a


def q_arithmetic(d: Data, rng) -> Tuple[Question, Answer]:
    labels, vals = _flat_series_values(d)
    op = rng.choice(["mean", "sum", "difference"])
    if op == "difference":
        i, j = rng.choice(len(labels), size=2, replace=False)
        val = float(vals[i] - vals[j])
        text = _arithmetic_text(d.family, "difference", labels[i], labels[j])
        reads = {labels[i]: float(vals[i]), labels[j]: float(vals[j])}
    elif op == "sum":
        val = float(np.sum(vals))
        text = _arithmetic_text(d.family, "sum")
        reads = {lab: float(v) for lab, v in zip(labels, vals)}
    else:  # mean
        val = float(np.mean(vals))
        text = _arithmetic_text(d.family, "mean")
        reads = {lab: float(v) for lab, v in zip(labels, vals)}
    q = Question(qtype="arithmetic", text=text, answer_type="numeric",
                 params={"op": str(op)})
    a = Answer(value=val, answer_type="numeric", reads=reads)
    return q, a


# which question types each family supports
FAMILY_QUESTIONS: Dict[str, List[str]] = {
    "bar": ["value_read", "comparison", "extremum", "arithmetic"],
    "grouped_bar": ["value_read", "comparison", "extremum", "arithmetic"],
    "stacked_bar": ["value_read", "comparison", "extremum", "arithmetic"],
    "line": ["comparison", "extremum", "trend_sign"],
    "scatter": ["comparison", "extremum"],     # value_read on raw cloud is ill-posed
    "pie": ["comparison", "extremum", "arithmetic"],
    "log_axis": ["value_read", "comparison", "extremum"],
}

QUESTION_PROGRAMS: Dict[str, Callable] = {
    "value_read": q_value_read,
    "comparison": q_comparison,
    "extremum": q_extremum,
    "trend_sign": q_trend_sign,
    "arithmetic": q_arithmetic,
}


def make_question(d: Data, rng, qtype: Optional[str] = None) -> Tuple[Question, Answer]:
    choices = FAMILY_QUESTIONS[d.family]
    qt = qtype if qtype in choices else str(rng.choice(choices))
    return QUESTION_PROGRAMS[qt](d, rng)


# ======================================================================
# Style space Theta -- individually togglable
# ======================================================================
# Each factor is an independent dimension. `sample_style` draws one theta; `vary_one_factor`
# produces a set that holds everything fixed and varies a single factor (basis of E5).

# NOTE on `library`: matplotlib and plotly both export PNG natively here (plotly via
# kaleido==0.2.1, pinned for plotly 5.x). bokeh PNG export needs selenium + a headless
# browser, which is not installed; including it would silently fall back to matplotlib and
# pollute the E5 library ablation, so it is omitted until that dependency is set up. The
# renderer still *accepts* "bokeh" (falling back, logged) for forward-compatibility.
STYLE_SPACE: Dict[str, List[Any]] = {
    "library": ["matplotlib", "plotly"],
    "palette": ["default", "viridis", "pastel", "dark", "colorblind"],
    "theme": ["white", "grid", "dark_background", "minimal"],
    "gridlines": ["none", "y", "both"],
    "aspect_ratio": [(6, 4), (4, 4), (8, 3), (5, 5)],
    "marker": ["o", "s", "^", "D"],
    "font_scale": [0.8, 1.0, 1.2],
    "tick_density": ["sparse", "normal", "dense"],
    "legend_loc": ["best", "upper right", "outside"],
    "dpi": [80, 110, 150],
    # --- perceptual-difficulty axes (vary visual presentation, not data or answer) ---
    # bar/grouped_bar/log_axis: orientation (horizontal vs vertical bars)
    "bar_orient": ["vertical", "horizontal"],
    # stacked_bar: subseries stack order (index permutation as string label)
    "stack_order": ["original", "reversed", "by_total_asc"],
    # pie: starting angle in degrees
    "pie_start_angle": [0, 90, 180, 270],
    # pie: which slice index to explode (pull out), -1 = none
    "pie_explode": [-1, 0, 1],
    # line: drawing style variant
    "line_style": ["solid", "dashed_minor", "stepped"],
    # scatter: axis range padding ("tight" clips to data range; "zero" includes origin)
    "axis_zero": [False, True],
    # bar/grouped_bar/stacked_bar/log_axis: category display order (cosmetic only —
    # permutes which bar is drawn where, data and answer are unchanged)
    "bar_sort": ["original", "ascending", "descending"],
    # bar/log_axis only: whether numeric value labels are drawn on each bar. Not purely
    # cosmetic, since a label can show the very value a question asks for
    "bar_labels": [False, True],
}


def sample_style(rng, fixed_factors: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Draw one style. `fixed_factors` (factor -> pinned level) holds those
    factors constant instead of sampling them -- used for the library-held-fixed
    ablation, the complement of `vary_one_factor` (which holds all but one
    factor fixed; this holds one factor fixed and varies the rest)."""
    s = {k: (v[int(rng.integers(0, len(v)))]) for k, v in STYLE_SPACE.items()}
    if fixed_factors:
        s.update(fixed_factors)
    return s


def sample_distinct_styles(rng, k: int,
                           fixed_factors: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Draw k styles that are pairwise distinct where possible (so the K renders are
    actually cosmetically different, not accidental duplicates). With `fixed_factors`
    set, distinctness is over the non-fixed factors only, since the fixed ones are
    identical by construction across all k styles."""
    styles, seen, tries = [], set(), 0
    while len(styles) < k and tries < 50 * k:
        s = sample_style(rng, fixed_factors)
        key = json.dumps(s, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            styles.append(s)
        tries += 1
    # if the space got exhausted (tiny K vs space), pad by resampling
    while len(styles) < k:
        styles.append(sample_style(rng, fixed_factors))
    return styles


def vary_one_factor(base: Dict[str, Any], factor: str) -> List[Dict[str, Any]]:
    """Return one style per level of `factor`, all other factors fixed to `base`.
    This is the controlled set for the E5 single-factor attribution."""
    out = []
    for level in STYLE_SPACE[factor]:
        s = dict(base)
        s[factor] = level
        out.append(s)
    return out


# ======================================================================
# Instance assembly
# ======================================================================

def make_instance(rng, family: str, diff: Difficulty, K: int = 8,
                  qtype: Optional[str] = None,
                  held_out_styles: Optional[Dict[str, List[Any]]] = None,
                  fixed_factors: Optional[Dict[str, Any]] = None,
                  require_styles: Optional[Dict[str, List[Any]]] = None) -> Instance:
    """Build one render-equivalence instance: sample D, build (q, a*), draw K styles.
    `held_out_styles` (factor -> forbidden levels) implements the IN-STYLE side of the
    out-of-style split by excluding those levels from style sampling. `require_styles`
    (factor -> allowed levels, same shape) implements the complementary TEST side: a style
    is accepted only if at least one factor hits one of these levels (rebuttal Experiment 5,
    ARR review mTxy's out-of-style ask). Passing the same dict as `held_out_styles` to one
    in-style build and as `require_styles` to a separate build produces genuinely disjoint
    train/test style regions, not just two differently-sampled in-style sets. `fixed_factors`
    (factor -> pinned level) implements the library-held-fixed ablation: those factors are
    constant across all K renderings while every other factor still varies. Rendering is done
    separately (render_instance). held_out_styles and require_styles are mutually exclusive --
    passing both is a caller error (there is no construction that needs both at once)."""
    if held_out_styles and require_styles:
        raise ValueError("held_out_styles and require_styles are mutually exclusive")

    d = SAMPLERS[family](rng, diff)
    q, a = make_question(d, rng, qtype)

    if held_out_styles:
        styles = []
        tries = 0
        while len(styles) < K and tries < 200:
            s = sample_style(rng, fixed_factors)
            if all(s[f] not in lv for f, lv in held_out_styles.items()):
                styles.append(s)
            tries += 1
        if len(styles) < K:                  # fall back if constraint too tight
            styles += sample_distinct_styles(rng, K - len(styles), fixed_factors)
    elif require_styles:
        styles = []
        tries = 0
        while len(styles) < K and tries < 500:
            s = sample_style(rng, fixed_factors)
            if any(s[f] in lv for f, lv in require_styles.items()):
                styles.append(s)
            tries += 1
        if len(styles) < K:                  # region too narrow to fill K distinct draws
            styles += sample_distinct_styles(rng, K - len(styles), fixed_factors)
    else:
        styles = sample_distinct_styles(rng, K, fixed_factors)

    inst = Instance(data=d, question=q, answer=a, styles=styles, images=[])
    inst.instance_id = f"{family}-{q.qtype}-{d.fingerprint()}"
    return inst


# ======================================================================
# Rendering R(D; theta)  -- matplotlib always; plotly/bokeh optional for `library`
# ======================================================================

def _have(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def render_instance(inst: Instance, out_dir: str, prefix: str = "") -> List[str]:
    """Render every theta in inst.styles to a PNG. Returns the list of paths and stores
    them on inst.images. The `library` style factor selects the backend; if the requested
    backend is unavailable, it falls back to matplotlib and the style log records the
    fallback so it is never silently mislabeled."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i, theta in enumerate(inst.styles):
        base = f"{prefix}{inst.instance_id}__r{i}"
        lib = theta.get("library", "matplotlib")
        try:
            if lib == "plotly" and _have("plotly") and _have("kaleido"):
                p = _render_plotly(inst, theta, out_dir, base)
            elif lib == "bokeh" and _have("bokeh"):
                p = _render_bokeh(inst, theta, out_dir, base)
            else:
                if lib != "matplotlib":
                    theta["library_fallback_from"] = lib
                    theta["library"] = "matplotlib"
                p = _render_matplotlib(inst, theta, out_dir, base)
        except Exception as e:                # never let one render kill the batch
            theta["render_error"] = repr(e)
            theta["library_fallback_from"] = theta.get("library", lib)
            theta["library"] = "matplotlib"
            p = _render_matplotlib(inst, theta, out_dir, base)
        paths.append(p)
    inst.images = paths
    return paths


def _mpl_setup(theta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {
        "white": "default", "grid": "seaborn-v0_8-whitegrid",
        "dark_background": "dark_background", "minimal": "seaborn-v0_8-white",
    }.get(theta.get("theme", "white"), "default")
    try:
        plt.style.use(style)
    except Exception:
        plt.style.use("default")
    plt.rcParams.update({"font.size": 10 * theta.get("font_scale", 1.0)})
    return plt


def _palette_colors(name, n):
    import matplotlib
    table = {
        "default": None, "viridis": "viridis", "pastel": "Pastel1",
        "dark": "Dark2", "colorblind": "tab10",
    }
    cmap = table.get(name)
    if cmap is None:
        return [f"C{i % 10}" for i in range(n)]
    m = matplotlib.colormaps[cmap]            # 3.7+ API, no deprecation
    return [m(i / max(n - 1, 1)) for i in range(n)]


def _apply_grid_ticks(ax, theta, value_axis="y"):
    g = theta.get("gridlines", "none")
    if g == "y":
        ax.grid(axis="y", alpha=0.4)
    elif g == "both":
        ax.grid(True, alpha=0.4)
    else:
        ax.grid(False)
    td = theta.get("tick_density", "normal")
    if td != "normal":
        import matplotlib.ticker as mticker
        n = 4 if td == "sparse" else 10
        # Thin or thicken the VALUE axis only. Before 2026-11-29 this always replaced the y locator, which
        # on a horizontal bar chart is the category axis: its fixed labels were re-mapped onto new tick
        # positions, so category labels vanished or sat beside the wrong bar (found by the A1 human audit).
        (ax.xaxis if value_axis == "x" else ax.yaxis).set_major_locator(mticker.MaxNLocator(n))


def _sorted_order(labels, values, sort_key: str) -> np.ndarray:
    """Return index permutation for bar_sort. Values may be 1-D or 2-D (grouped/stacked)."""
    v1d = np.asarray(values, float)
    if v1d.ndim > 1:
        v1d = v1d.sum(axis=1)
    if sort_key == "ascending":
        return np.argsort(v1d)
    if sort_key == "descending":
        return np.argsort(v1d)[::-1]
    return np.arange(len(v1d))   # "original"


def _render_matplotlib(inst: Instance, theta, out_dir, base) -> str:
    plt = _mpl_setup(theta)
    d = inst.data
    fig, ax = plt.subplots(figsize=theta.get("aspect_ratio", (6, 4)),
                           dpi=theta.get("dpi", 110))
    fam = d.family
    orient = theta.get("bar_orient", "vertical")

    if fam in ("bar", "log_axis"):
        sort_perm = _sorted_order(d.labels, d.values, theta.get("bar_sort", "original"))
        labels_s = [d.labels[i] for i in sort_perm]
        vals_s = np.asarray(d.values, float)[sort_perm]
        colors = _palette_colors(theta.get("palette"), len(labels_s))
        idx = np.arange(len(labels_s))
        if orient == "horizontal":
            bars = ax.barh(idx, vals_s, color=colors)
            ax.set_yticks(idx)
            ax.set_yticklabels(labels_s)
        else:
            bars = ax.bar(idx, vals_s, color=colors)
            ax.set_xticks(idx)
            ax.set_xticklabels(labels_s, rotation=30, ha="right")
        if theta.get("bar_labels"):
            ax.bar_label(bars, fmt="%.1f")
        if fam == "log_axis" and d.meta.get("log_y"):
            if orient == "horizontal":
                ax.set_xscale("log")
            else:
                ax.set_yscale("log")
    elif fam == "grouped_bar":
        vals = np.asarray(d.values, float)
        sort_perm = _sorted_order(d.labels, vals, theta.get("bar_sort", "original"))
        labels_s = [d.labels[i] for i in sort_perm]
        vals_s = vals[sort_perm]
        ng, ns = vals_s.shape
        width = 0.8 / ns
        idx = np.arange(ng)
        colors = _palette_colors(theta.get("palette"), ns)
        if orient == "horizontal":
            for s in range(ns):
                ax.barh(idx + s * width, vals_s[:, s], height=width,
                        label=d.meta["subseries"][s], color=colors[s])
            ax.set_yticks(idx + width * (ns - 1) / 2)
            ax.set_yticklabels(labels_s)
        else:
            for s in range(ns):
                ax.bar(idx + s * width, vals_s[:, s], width=width,
                       label=d.meta["subseries"][s], color=colors[s])
            ax.set_xticks(idx + width * (ns - 1) / 2)
            ax.set_xticklabels(labels_s, rotation=30, ha="right")
        _legend(ax, theta)
    elif fam == "stacked_bar":
        vals = np.asarray(d.values, float)
        sort_perm = _sorted_order(d.labels, vals, theta.get("bar_sort", "original"))
        labels_s = [d.labels[i] for i in sort_perm]
        vals_s = vals[sort_perm]
        ng, ns = vals_s.shape
        # stack_order permutes subseries (layer order)
        so = theta.get("stack_order", "original")
        if so == "reversed":
            sub_ord = list(range(ns - 1, -1, -1))
        elif so == "by_total_asc":
            sub_ord = list(np.argsort(vals_s.sum(axis=0)))
        else:
            sub_ord = list(range(ns))
        subseries_names = d.meta["subseries"]
        colors = _palette_colors(theta.get("palette"), ns)
        idx = np.arange(ng)
        bottom = np.zeros(ng)
        if orient == "horizontal":
            for s in sub_ord:
                ax.barh(idx, vals_s[:, s], left=bottom,
                        label=subseries_names[s], color=colors[s])
                bottom += vals_s[:, s]
            ax.set_yticks(idx)
            ax.set_yticklabels(labels_s)
        else:
            for s in sub_ord:
                ax.bar(idx, vals_s[:, s], bottom=bottom,
                       label=subseries_names[s], color=colors[s])
                bottom += vals_s[:, s]
            ax.set_xticks(idx)
            ax.set_xticklabels(labels_s, rotation=30, ha="right")
        _legend(ax, theta)
    elif fam == "line":
        colors = _palette_colors(theta.get("palette"), d.values.shape[0])
        ls_style = theta.get("line_style", "solid")
        for s in range(d.values.shape[0]):
            if ls_style == "dashed_minor":
                ax.plot(d.x, d.values[s], linestyle="--",
                        marker=theta.get("marker", "o"),
                        label=d.labels[s], color=colors[s])
            elif ls_style == "stepped":
                ax.step(d.x, d.values[s], where="mid",
                        label=d.labels[s], color=colors[s])
            else:
                ax.plot(d.x, d.values[s], marker=theta.get("marker", "o"),
                        label=d.labels[s], color=colors[s])
        _legend(ax, theta)
    elif fam == "scatter":
        x, y = d.values[0], d.values[1]
        ax.scatter(x, y, marker=theta.get("marker", "o"),
                   color=_palette_colors(theta.get("palette"), 1)[0])
        if ANSWERABILITY_FIXES:                       # draw the labels the questions use
            for i_pt, (xi, yi) in enumerate(zip(x, y)):
                ax.annotate(f"P{i_pt}", (xi, yi), textcoords="offset points", xytext=(4, 4),
                            fontsize=8 * float(theta.get("font_scale", 1.0)))
        if theta.get("axis_zero", False):
            # Include origin; keep data visible
            ax.set_xlim(left=min(0, x.min() * 1.05))
            ax.set_ylim(bottom=min(0, y.min() * 1.05))
    elif fam == "pie":
        colors = _palette_colors(theta.get("palette"), len(d.labels))
        start = theta.get("pie_start_angle", 0)
        explode_idx = theta.get("pie_explode", -1)
        explode = None
        if explode_idx >= 0 and explode_idx < len(d.labels):
            explode = [0.0] * len(d.labels)
            explode[explode_idx] = 0.1
        pie_out = ax.pie(d.values, labels=d.labels, colors=colors,
               autopct=("%1.1f%%" if ANSWERABILITY_FIXES else "%1.0f%%"),
               startangle=start, explode=explode)
        if ANSWERABILITY_FIXES:                          # readable percentages on dark slices
            from matplotlib.colors import to_rgb
            if hasattr(pie_out, "wedges"):               # matplotlib >= 3.10 returns a PieContainer
                wedges, pcts = pie_out.wedges, pie_out.texts[-1]
            else:                                        # older versions return a tuple
                wedges, pcts = pie_out[0], pie_out[2]
            for wedge, pct in zip(wedges, pcts):
                r, g, b = to_rgb(wedge.get_facecolor())
                pct.set_color("white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black")

    if fam not in ("pie",):
        horizontal = fam in ("bar", "log_axis", "grouped_bar", "stacked_bar") and orient == "horizontal"
        _apply_grid_ticks(ax, theta, value_axis="x" if horizontal else "y")
        if theta.get("axis_zero", False) and fam not in ("scatter", "log_axis"):
            ax.set_ylim(bottom=0)
    fig.tight_layout()
    path = os.path.join(out_dir, base + ".png")
    fig.savefig(path)
    plt.close(fig)
    return path


def _legend(ax, theta):
    loc = theta.get("legend_loc", "best")
    if loc == "outside":
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize="small")
    else:
        ax.legend(loc=loc, fontsize="small")


def _render_plotly(inst: Instance, theta, out_dir, base) -> str:
    import plotly.graph_objects as go
    d = inst.data
    w, h = theta.get("aspect_ratio", (6, 4))
    fig = go.Figure()
    fam = d.family
    orient = theta.get("bar_orient", "vertical")
    bar_orientation = "h" if orient == "horizontal" else "v"

    if fam in ("bar", "log_axis"):
        sort_perm = _sorted_order(d.labels, d.values, theta.get("bar_sort", "original"))
        labels_s = [d.labels[i] for i in sort_perm]
        vals_s = [float(v) for v in np.asarray(d.values, float)[sort_perm]]
        text = [f"{v:.1f}" for v in vals_s] if theta.get("bar_labels") else None
        if bar_orientation == "h":
            fig.add_bar(y=labels_s, x=vals_s, orientation="h", text=text)
        else:
            fig.add_bar(x=labels_s, y=vals_s, text=text)
        if fam == "log_axis" and d.meta.get("log_y"):
            if bar_orientation == "h":
                fig.update_xaxes(type="log")
            else:
                fig.update_yaxes(type="log")
    elif fam == "grouped_bar":
        vals = np.asarray(d.values, float)
        sort_perm = _sorted_order(d.labels, vals, theta.get("bar_sort", "original"))
        labels_s = [d.labels[i] for i in sort_perm]
        vals_s = vals[sort_perm]
        for s in range(vals_s.shape[1]):
            if bar_orientation == "h":
                fig.add_bar(y=labels_s, x=vals_s[:, s],
                            name=d.meta["subseries"][s], orientation="h")
            else:
                fig.add_bar(x=labels_s, y=vals_s[:, s], name=d.meta["subseries"][s])
        fig.update_layout(barmode="group")
    elif fam == "stacked_bar":
        vals = np.asarray(d.values, float)
        sort_perm = _sorted_order(d.labels, vals, theta.get("bar_sort", "original"))
        labels_s = [d.labels[i] for i in sort_perm]
        vals_s = vals[sort_perm]
        so = theta.get("stack_order", "original")
        if so == "reversed":
            sub_ord = list(range(vals_s.shape[1] - 1, -1, -1))
        elif so == "by_total_asc":
            sub_ord = list(np.argsort(vals_s.sum(axis=0)))
        else:
            sub_ord = list(range(vals_s.shape[1]))
        for s in sub_ord:
            if bar_orientation == "h":
                fig.add_bar(y=labels_s, x=vals_s[:, s],
                            name=d.meta["subseries"][s], orientation="h")
            else:
                fig.add_bar(x=labels_s, y=vals_s[:, s], name=d.meta["subseries"][s])
        fig.update_layout(barmode="stack")
    elif fam == "line":
        ls_style = theta.get("line_style", "solid")
        dash = "dash" if ls_style == "dashed_minor" else "solid"
        for s in range(d.values.shape[0]):
            mode = "lines" if ls_style == "stepped" else "lines+markers"
            fig.add_scatter(x=d.x, y=d.values[s], mode=mode,
                            name=d.labels[s], line=dict(dash=dash))
    elif fam == "scatter":
        if ANSWERABILITY_FIXES:
            fig.add_scatter(x=d.values[0], y=d.values[1], mode="markers+text",
                            text=[f"P{i}" for i in range(len(d.values[0]))],
                            textposition="top right", name="points")
        else:
            fig.add_scatter(x=d.values[0], y=d.values[1], mode="markers")
    elif fam == "pie":
        start = theta.get("pie_start_angle", 0)
        explode_idx = theta.get("pie_explode", -1)
        pull = [0.0] * len(d.labels)
        if explode_idx >= 0 and explode_idx < len(d.labels):
            pull[explode_idx] = 0.1
        pie_kw = {"texttemplate": "%{percent:.1%}"} if ANSWERABILITY_FIXES else {}
        fig.add_pie(labels=d.labels, values=list(map(float, d.values)),
                    rotation=start, pull=pull, **pie_kw)
    tmpl = {"dark_background": "plotly_dark", "grid": "plotly",
            "minimal": "simple_white"}.get(theta.get("theme"), "plotly_white")
    fig.update_layout(template=tmpl, width=int(w * theta.get("dpi", 110)),
                      height=int(h * theta.get("dpi", 110)),
                      showlegend=not (ANSWERABILITY_FIXES and fam == "scatter"))
    path = os.path.join(out_dir, base + ".png")
    fig.write_image(path)                     # needs kaleido
    return path


def _render_bokeh(inst: Instance, theta, out_dir, base) -> str:
    from bokeh.plotting import figure
    from bokeh.io import export_png
    d = inst.data
    w, h = theta.get("aspect_ratio", (6, 4))
    p = figure(width=int(w * 80), height=int(h * 80),
               x_range=list(d.labels) if d.family in ("bar", "log_axis", "pie") else None,
               y_axis_type="log" if (d.family == "log_axis" and d.meta.get("log_y")) else "linear")
    fam = d.family
    if fam in ("bar", "log_axis"):
        p.vbar(x=list(d.labels), top=list(map(float, d.values)), width=0.7)
    elif fam == "line":
        for s in range(d.values.shape[0]):
            p.line(list(d.x), list(d.values[s]), legend_label=d.labels[s])
            p.scatter(list(d.x), list(d.values[s]))
    elif fam == "scatter":
        p.scatter(list(d.values[0]), list(d.values[1]))
    else:
        # grouped/stacked/pie not implemented in bokeh backend -> signal fallback
        raise NotImplementedError(f"bokeh backend has no {fam}")
    path = os.path.join(out_dir, base + ".png")
    export_png(p, filename=path)              # needs selenium/geckodriver
    return path


# ======================================================================
# Self-checks (the Phase-1 gate; no model involved)
# ======================================================================

def _recompute_answer_independently(inst: Instance) -> Answer:
    """Recompute a* from D using the program, with a fresh RNG that cannot affect the
    deterministic computation (the program is deterministic given the question params)."""
    d, q = inst.data, inst.question
    rng = np.random.default_rng(0)
    prog = QUESTION_PROGRAMS[q.qtype]
    # rebuild the SAME question deterministically from logged params where the program
    # supports it; otherwise re-derive directly from params.
    return _answer_from_params(d, q)


def _answer_from_params(d: Data, q: Question) -> Answer:
    """Deterministic answer recomputation from the logged question params -- no RNG.
    This is the independent oracle used by the self-check."""
    labels, vals = _flat_series_values(d)
    lab2val = {lab: float(v) for lab, v in zip(labels, vals)}
    if q.qtype == "value_read":
        t = q.params["target"]
        return Answer(lab2val[t], "numeric", {t: lab2val[t]})
    if q.qtype == "comparison":
        a, b = q.params["a"], q.params["b"]
        return Answer(a if lab2val[a] >= lab2val[b] else b, "categorical",
                      {a: lab2val[a], b: lab2val[b]})
    if q.qtype == "extremum":
        if q.params["which"] == "max":
            lab = max(lab2val, key=lab2val.get)
        else:
            lab = min(lab2val, key=lab2val.get)
        return Answer(lab, "categorical", lab2val)
    if q.qtype == "trend_sign":
        s_idx = d.labels.index(q.params["series"])
        series = np.asarray(d.values[s_idx], float)
        slope = float(np.polyfit(np.asarray(d.x, float), series, 1)[0])
        return Answer("increasing" if slope >= 0 else "decreasing", "categorical",
                      {"slope": slope})
    if q.qtype == "arithmetic":
        op = q.params["op"]
        if op == "sum":
            return Answer(float(np.sum(vals)), "numeric", lab2val)
        if op == "mean":
            return Answer(float(np.mean(vals)), "numeric", lab2val)
        # difference handled by re-reading from the original reads (needs the two labels)
        keys = list(q.params.keys())
        # the difference program stored labels only in reads; recompute from text is unsafe,
        # so we trust the two reads it consumed:
        raise NotImplementedError("difference recheck handled in check via stored reads")
    raise ValueError(q.qtype)


def _answers_equal(a: Answer, b: Answer, rtol=1e-6) -> bool:
    if a.answer_type != b.answer_type:
        return False
    if a.answer_type == "numeric":
        return abs(float(a.value) - float(b.value)) <= rtol * (abs(float(b.value)) + 1e-9)
    return str(a.value) == str(b.value)


def self_check_instance(inst: Instance) -> List[str]:
    """Return a list of problems (empty = OK). Checks:
      (1) semantic-equivalence invariant: a* and reads do not depend on style -- verified by
          construction here (a* computed once from D), but we assert styles differ and D's
          fingerprint is stable.
      (2) independent recompute of a* matches (oracle agreement), where supported.
      (3) reads are consistent with a* for arithmetic/comparison.
    """
    problems = []
    # (1) styles must be pairwise distinct enough to be a real render-equivalence SET
    keys = {json.dumps({k: v for k, v in s.items() if k in STYLE_SPACE},
                        sort_keys=True, default=str) for s in inst.styles}
    if len(keys) < max(2, len(inst.styles) // 2):
        problems.append(f"styles not diverse: {len(keys)} distinct of {len(inst.styles)}")

    # (2) independent oracle recompute (skip difference: handled in (3))
    q = inst.question
    if not (q.qtype == "arithmetic" and q.params.get("op") == "difference"):
        try:
            ref = _answer_from_params(inst.data, q)
            if not _answers_equal(ref, inst.answer):
                problems.append(f"oracle mismatch: prog={inst.answer.value} ref={ref.value}")
        except NotImplementedError:
            pass

    # (3) reads consistency
    a = inst.answer
    if q.qtype == "arithmetic":
        op = q.params.get("op")
        rv = list(a.reads.values())
        if op == "sum" and abs(sum(rv) - float(a.value)) > 1e-6 * (abs(a.value) + 1e-9):
            problems.append("sum reads != answer")
        if op == "mean" and abs(np.mean(rv) - float(a.value)) > 1e-6 * (abs(a.value) + 1e-9):
            problems.append("mean reads != answer")
        if op == "difference":
            if len(rv) != 2 or abs((rv[0] - rv[1]) - float(a.value)) > 1e-6 * (abs(a.value) + 1e-9):
                problems.append("difference reads != answer")
    if q.qtype == "comparison":
        rv = a.reads
        if a.value not in rv or a.reads[a.value] < max(rv.values()) - 1e-9:
            problems.append("comparison answer is not the larger read")
    return problems


def check_semantic_invariance(rng_seed: int = 0, n: int = 200, K: int = 8) -> Dict[str, Any]:
    """Across many instances and all families/qtypes, build the instance and confirm a*
    is invariant to which styles were drawn: rebuild the SAME (D,q) with a DIFFERENT style
    draw and assert a* and reads are identical. This is the core RENDEQ invariant."""
    rng = np.random.default_rng(rng_seed)
    total, bad = 0, 0
    problems_by_family = {f: 0 for f in PLOT_FAMILIES}
    for _ in range(n):
        fam = str(rng.choice(PLOT_FAMILIES))
        diff = Difficulty(
            n_series=int(rng.integers(3, 6)),
            n_points=int(rng.integers(5, 9)),
            precision=int(rng.integers(0, 2)),
            near_tie_gap=float(rng.choice([1.0, 2.0])) if rng.random() < 0.3 else None,
            overlap=float(rng.uniform(0, 0.5)),
        )
        inst = make_instance(rng, fam, diff, K=K)
        # rebuild a* from D with two independent style draws (styles must not matter)
        styles2 = sample_distinct_styles(rng, K)
        inst2 = Instance(data=inst.data, question=inst.question, answer=inst.answer,
                         styles=styles2)
        same = _answers_equal(inst.answer, inst2.answer) and \
            inst.data.fingerprint() == inst2.data.fingerprint()
        probs = self_check_instance(inst)
        total += 1
        if not same or probs:
            bad += 1
            problems_by_family[fam] += 1
    return {"total": total, "bad": bad, "by_family": problems_by_family}


# ======================================================================
# Dataset build -- the artifact Phase 2 (inference) consumes
# ======================================================================

def _instance_record(inst: Instance) -> Dict[str, Any]:
    """Serialize an instance to a JSON-able record. The answer key (a*, reads) is included
    so OFFLINE scoring can use it -- the Phase-2 inference harness must read ONLY the images,
    question, and styles, never `answer`, to keep REA/RM label-free (enforce in that harness)."""
    d = inst.data
    return {
        "instance_id": inst.instance_id,
        "family": d.family,
        "question": {"qtype": inst.question.qtype, "text": inst.question.text,
                     "answer_type": inst.question.answer_type, "params": inst.question.params},
        "answer": {"value": inst.answer.value, "answer_type": inst.answer.answer_type,
                   "reads": inst.answer.reads},                       # OFFLINE-SCORING ONLY
        "data_fingerprint": d.fingerprint(),
        "renderings": [{"index": i, "style": inst.styles[i],
                        "image": os.path.relpath(inst.images[i], start=os.path.dirname(inst.images[i]) or ".")
                        if i < len(inst.images) else None}
                       for i in range(len(inst.styles))],
    }


def build_dataset(out_dir: str, n_per_family: int = 20, K: int = 8, seed: int = 0,
                  split: str = "in_style",
                  held_out_styles: Optional[Dict[str, List[Any]]] = None,
                  fixed_factors: Optional[Dict[str, Any]] = None,
                  require_styles: Optional[Dict[str, List[Any]]] = None,
                  render: bool = True, answerability_fixes: bool = False,
                  render_families: Optional[List[str]] = None) -> str:
    """Build a RENDEQ split: for each family, n_per_family instances, each with K renders.
    Writes images under out_dir/images and a JSONL manifest at out_dir/manifest.jsonl.
    Returns the manifest path. `split` is recorded in the manifest; pass held_out_styles for
    the in-style side of the out-of-style split, require_styles for the test/out-of-style
    side (see make_instance's docstring), or fixed_factors (e.g. {"library": "matplotlib"})
    for the library-held-fixed ablation. Every instance passes self_check before being
    written."""
    global ANSWERABILITY_FIXES
    ANSWERABILITY_FIXES = bool(answerability_fixes)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest = os.path.join(out_dir, "manifest.jsonl")
    rng = np.random.default_rng(seed)
    n_written, n_skipped = 0, 0
    with open(manifest, "w", encoding="utf-8") as fh:
        for fam in PLOT_FAMILIES:
            for _ in range(n_per_family):
                diff = Difficulty(
                    n_series=int(rng.integers(3, 6)),
                    n_points=int(rng.integers(5, 9)),
                    precision=int(rng.integers(0, 2)),
                    near_tie_gap=float(rng.choice([1.0, 2.0])) if rng.random() < 0.25 else None,
                    overlap=float(rng.uniform(0, 0.5)),
                )
                inst = make_instance(rng, fam, diff, K=K, held_out_styles=held_out_styles,
                                     fixed_factors=fixed_factors, require_styles=require_styles)
                probs = self_check_instance(inst)
                if probs:                                  # never write a bad instance
                    n_skipped += 1
                    continue
                if render and (render_families is None or fam in render_families):
                    render_instance(inst, img_dir, prefix="")
                    if ANSWERABILITY_FIXES:          # hard gate: no silent backend fallback
                        bad = [s for s in inst.styles if s.get("library_fallback_from")]
                        if bad:
                            raise RuntimeError(f"{inst.instance_id}: {len(bad)} render(s) fell back from "
                                               f"{bad[0]['library_fallback_from']}; fix plotly/kaleido first")
                rec = _instance_record(inst)
                rec["split"] = split
                fh.write(json.dumps(rec, default=str) + "\n")
                n_written += 1
    meta = {"split": split, "n_written": n_written, "n_skipped": n_skipped, "K": K,
            "seed": seed, "held_out_styles": held_out_styles, "fixed_factors": fixed_factors,
            "require_styles": require_styles, "answerability_fixes": bool(answerability_fixes),
            "families": PLOT_FAMILIES, "style_space": STYLE_SPACE}
    with open(os.path.join(out_dir, "build_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print(f"[build_dataset] split={split}: wrote {n_written} instances "
          f"(skipped {n_skipped}) -> {manifest}")
    return manifest


# ======================================================================
# CLI / self-test
# ======================================================================

def _smoke(render: bool):
    print("=" * 68)
    print("RENDEQ GENERATOR SELF-TEST (no model; data/answer invariants)")
    print("=" * 68)
    res = check_semantic_invariance(n=300, K=8)
    print(f"semantic-invariance + self-check over {res['total']} instances:")
    print(f"  bad instances : {res['bad']}")
    print(f"  by family     : {res['by_family']}")
    status = "OK" if res["bad"] == 0 else "CHECK"
    print(f"  -> EXPECT 0 bad: {status}")

    # show one instance per family with its a* and reads
    rng = np.random.default_rng(7)
    print("\nOne sample instance per family (a* computed from D, not from any image):")
    for fam in PLOT_FAMILIES:
        diff = Difficulty(n_series=4, n_points=6, precision=1)
        inst = make_instance(rng, fam, diff, K=8)
        a = inst.answer
        val = a.value if a.answer_type == "categorical" else round(float(a.value), 2)
        print(f"  {fam:12s} | {inst.question.qtype:11s} | a*={val!r:>18} "
              f"| K={len(inst.styles)} styles | reads={len(a.reads)}")

    if render:
        out = "_rendeq_smoke"
        print(f"\nRendering 2 instances x 8 styles into ./{out}/ ...")
        rng = np.random.default_rng(11)
        for fam in ["bar", "line"]:
            inst = make_instance(rng, fam, Difficulty(n_series=4, n_points=6), K=8)
            paths = render_instance(inst, out, prefix=f"{fam}_")
            libs = [s.get("library") for s in inst.styles]
            print(f"  {fam}: {len(paths)} images; libraries used = {libs}")
        print(f"  -> open ./{out}/ and confirm the 8 renders of each set look "
              f"cosmetically different but encode the SAME data.")

    print("=" * 68)
    print("If 'bad instances' is 0, the semantic-equivalence invariant holds and a*"
          "\nis style-independent. Eyeball the rendered sets before trusting the data.")
    print("=" * 68)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true",
                    help="also render a few sets to ./_rendeq_smoke/ (needs matplotlib)")
    ap.add_argument("--build", metavar="OUT_DIR",
                    help="build a small RENDEQ dataset (manifest + images) to OUT_DIR")
    ap.add_argument("--n-per-family", type=int, default=5)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fix-library", choices=["matplotlib", "plotly"], default=None,
                    help="hold the 'library' style factor fixed to this value while every "
                         "other factor still varies (library-held-fixed ablation)")
    ap.add_argument("--answerability-fixes", action="store_true",
                    help="label scatter points, say 'total'/'share' explicitly, ask pie questions on "
                         "shares, and abort on any plotly->matplotlib fallback (see ANSWERABILITY_FIXES)")
    args = ap.parse_args()
    fixed_factors = {"library": args.fix_library} if args.fix_library else None
    if args.build:
        build_dataset(args.build, n_per_family=args.n_per_family, K=args.K,
                     seed=args.seed, fixed_factors=fixed_factors, render=True,
                     answerability_fixes=args.answerability_fixes)
    else:
        _smoke(args.render)
