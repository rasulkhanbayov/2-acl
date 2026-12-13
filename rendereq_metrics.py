#!/usr/bin/env python3
"""
rendereq_metrics.py
===================
Reference implementation for the RENDEQ paper (an earlier title was "Agreement Is Concentration,
Not Correctness"). NOTE (release): rea_categorical, rm_categorical and is_correct match labels
as exact strings. The paper matches categorical answers after trimming and case folding, as
analysis/recompute_merged.py does.

Contents
--------
1. The two label-free quantities:
     REA (render-equivalence agreement)  -- estimates concentration
     RM  (render marginalization)        -- estimates where the mass sits
   plus the two RENDEQ diagnostics (RFR, RER).

2. Offline evaluation utilities (these need ground truth):
     AUROC, risk-coverage curve + AUC, ECE, McNemar.

3. CLUSTER bootstrap over instances. The paper's pooled comparison was
   computed over 1050 instance-model pairs as if they were independent.
   They are not: the same 350 instances appear once per model. Use
   cluster_bootstrap_auroc_diff() instead.

4. reconcile() -- reads a long-format results CSV and recomputes every
   headline number in the paper from a single source of truth, then
   reports any table cell that disagrees. This exists because the
   submitted draft contained two mutually inconsistent runs.

5. library_held_fixed() -- the mechanism-isolation ablation. Recomputes
   REA AUROC and RM accuracy on render-equivalence sets in which the
   plotting-library factor is held constant. Needs NO new inference.

6. combine_rea_b1() -- rank-average combination of REA and token
   log-probability with cross-validated AUROC, the cheap follow-up
   flagged in Section 6.1.

Design notes
------------
* numpy + stdlib only. No pandas, no sklearn, no scipy.
* Nothing here asserts a result. Every function COMPUTES from its input.
* The __main__ block runs a synthetic smoke test that checks the code
  behaves as the analysis predicts. It is a code sanity check, NOT a
  paper result.

Author note: AI-assisted draft. Verify the statistics independently
before quoting any number produced by this file.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict

import numpy as np

# ======================================================================
# Expected CSV schema (long format, one row per rendering)
# ======================================================================
# instance_id  str    stable id, SAME id across models and seeds
# family       str    bar | grouped_bar | stacked_bar | line | scatter | pie | log_axis
# model        str    e.g. qwen2.5-vl-7b
# seed         int    which draw of the style set
# render_idx   int    0 .. K-1 within (instance_id, model, seed)
# pred         str    parsed model answer
# gt           str    exact programmatic ground truth
# is_numeric   0/1    1 if the answer is continuous
# b1_logprob   float  mean token log-probability for this rendering
# f_<factor>   str    style factor level, e.g. f_library=matplotlib
#
# Everything the paper reports is derivable from this. Emit it once and
# regenerate every table from it.
REQUIRED_COLUMNS = (
    "instance_id", "family", "model", "seed",
    "render_idx", "pred", "gt", "is_numeric", "b1_logprob",
)

TAU = 0.05          # relative tolerance for numeric answers
EPS = 1e-9


# ======================================================================
# 1. Label-free quantities (no ground truth used anywhere in this block)
# ======================================================================
def _as_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def rea_categorical(answers) -> float:
    """Fraction of renderings agreeing with the modal answer. In (0, 1]."""
    answers = [str(a) for a in answers]
    if not answers:
        raise ValueError("empty answer set")
    vals, counts = np.unique(np.array(answers, dtype=object), return_counts=True)
    return float(counts.max()) / len(answers)


def rea_numeric(answers, tau: float = TAU, eps: float = EPS) -> float:
    """Fraction of renderings within relative tolerance tau of the median."""
    a = np.asarray(answers, dtype=float)
    if a.size == 0:
        raise ValueError("empty answer set")
    med = np.median(a)
    return float(np.mean(np.abs(a - med) / (np.abs(med) + eps) <= tau))


def rea_pair_categorical(answers) -> float:
    """Pairwise agreement rate over all C(K,2) render pairs. Unbiased for the
    collision probability A = sum_a P(a)^2 at any K, unlike the modal rea_categorical,
    which is upward-biased at finite K (Lemma 3 in the paper's appendix)."""
    answers = [str(a) for a in answers]
    k = len(answers)
    if k < 2:
        raise ValueError("need at least 2 renderings for a pairwise statistic")
    _, counts = np.unique(np.array(answers, dtype=object), return_counts=True)
    n_agree_pairs = sum(int(c) * (int(c) - 1) // 2 for c in counts)
    n_total_pairs = k * (k - 1) // 2
    return n_agree_pairs / n_total_pairs


def rea_pair_numeric(answers, tau: float = TAU, eps: float = EPS) -> float:
    """Pairwise agreement rate for numeric answers: fraction of render pairs
    whose values are within relative tolerance tau of each other."""
    a = np.asarray(answers, dtype=float)
    k = a.size
    if k < 2:
        raise ValueError("need at least 2 renderings for a pairwise statistic")
    n_agree, n_total = 0, 0
    for i in range(k):
        for j in range(i + 1, k):
            n_total += 1
            denom = (abs(a[i]) + abs(a[j])) / 2 + eps
            if abs(a[i] - a[j]) / denom <= tau:
                n_agree += 1
    return n_agree / n_total


def rm_categorical(answers):
    """Modal vote. Ties broken by first-seen order, matching the paper."""
    answers = [str(a) for a in answers]
    seen, counts = [], defaultdict(int)
    for a in answers:
        if a not in counts:
            seen.append(a)
        counts[a] += 1
    best = max(counts.values())
    for a in seen:                      # first-seen wins a tie
        if counts[a] == best:
            return a
    raise AssertionError("unreachable")


def rm_numeric(answers) -> float:
    """Median; at even K the mean of the two middle reads (at K=2 the mean of both; see the paper's K-ablation appendix)."""
    return float(np.median(np.asarray(answers, dtype=float)))


def render_flip_rate(answer_sets, numeric=False, tau=TAU, eps=EPS) -> float:
    """RFR: fraction of sets whose answer is not constant. Label-free."""
    flips = 0
    for ans in answer_sets:
        if numeric:
            a = np.asarray(ans, dtype=float)
            med = np.median(a)
            stable = np.all(np.abs(a - med) / (np.abs(med) + eps) <= tau)
            flips += 0 if stable else 1
        else:
            flips += 0 if len(set(map(str, ans))) == 1 else 1
    return flips / max(len(answer_sets), 1)


def render_equivalence_robustness(answer_sets, truths, numeric=False,
                                  tau=TAU, eps=EPS) -> float:
    """RER: style-averaged accuracy. Needs ground truth (evaluation only)."""
    accs = []
    for ans, t in zip(answer_sets, truths):
        if numeric:
            a = np.asarray(ans, dtype=float)
            correct = np.abs(a - float(t)) / (abs(float(t)) + eps) <= tau
        else:
            correct = np.array([str(x) == str(t) for x in ans])
        accs.append(correct.mean())
    return float(np.mean(accs)) if accs else 0.0


def is_correct(pred, gt, numeric: bool, tau: float = TAU, eps: float = EPS) -> int:
    """Scoring rule of the per-run pipeline (exact string match for labels). The paper's numbers
    use the case-folded rule of analysis/recompute_merged.py."""
    if numeric:
        p, g = _as_float(pred), _as_float(gt)
        if p is None or g is None:
            return 0
        return int(abs(p - g) / (abs(g) + eps) <= tau)
    return int(str(pred) == str(gt))


# ======================================================================
# 2. Offline evaluation utilities
# ======================================================================
def auroc(scores, correct) -> float:
    """Mann-Whitney form with average ranks for ties. 0.5 if one class."""
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=int)
    n_pos, n_neg = int((correct == 1).sum()), int((correct == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    uniq, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[correct == 1].sum() - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def risk_coverage(scores, correct):
    """Returns (coverage, risk, area under the risk-coverage curve)."""
    scores = np.asarray(scores, dtype=float)
    err = 1 - np.asarray(correct, dtype=int)
    err_sorted = err[np.argsort(-scores, kind="mergesort")]
    n = len(scores)
    k = np.arange(1, n + 1)
    coverage = k / n
    risk = np.cumsum(err_sorted) / k
    rc_auc = float(np.sum((risk[1:] + risk[:-1]) / 2.0 * np.diff(coverage)))
    return coverage, risk, rc_auc


def ece(confidences, correct, n_bins: int = 10) -> float:
    """Expected calibration error. `confidences` must already lie in [0,1]."""
    c = np.asarray(confidences, dtype=float)
    y = np.asarray(correct, dtype=int)
    bins = np.linspace(0, 1, n_bins + 1)
    total, n = 0.0, len(c)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (c > lo) & (c <= hi) if i > 0 else (c >= lo) & (c <= hi)
        if m.sum() == 0:
            continue
        total += (m.sum() / n) * abs(y[m].mean() - c[m].mean())
    return float(total)


def mcnemar(correct_a, correct_b):
    """Returns (b01, b10, continuity-corrected chi2). chi2 > 3.84 ~ p<0.05."""
    a = np.asarray(correct_a, dtype=int)
    b = np.asarray(correct_b, dtype=int)
    b01 = int(np.sum((a == 0) & (b == 1)))
    b10 = int(np.sum((a == 1) & (b == 0)))
    denom = b01 + b10
    chi2 = ((abs(b01 - b10) - 1) ** 2) / denom if denom > 0 else 0.0
    return b01, b10, float(chi2)


# ======================================================================
# 3. Cluster bootstrap  (fixes the pooled-comparison error)
# ======================================================================
def cluster_bootstrap_auroc_diff(instance_ids, score_a, score_b, correct,
                                 n_boot: int = 10000, alpha: float = 0.05,
                                 seed: int = 42):
    """
    Percentile CI for AUROC(score_a) - AUROC(score_b), resampling
    INSTANCES and carrying every row belonging to a resampled instance.

    Use this whenever the same instance contributes more than one row,
    for example when pooling several models over a shared instance set.
    Resampling rows instead of instances treats correlated observations
    as independent and yields an interval that is too narrow.

    Returns (point_estimate, lo, hi, two_sided_p_from_interval_inversion).
    """
    instance_ids = np.asarray(instance_ids)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    correct = np.asarray(correct, dtype=int)

    clusters, inverse = np.unique(instance_ids, return_inverse=True)
    rows_by_cluster = [np.where(inverse == c)[0] for c in range(len(clusters))]
    n_clusters = len(clusters)

    point = auroc(score_a, correct) - auroc(score_b, correct)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for t in range(n_boot):
        pick = rng.integers(0, n_clusters, n_clusters)
        idx = np.concatenate([rows_by_cluster[c] for c in pick])
        diffs[t] = auroc(score_a[idx], correct[idx]) - auroc(score_b[idx], correct[idx])

    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # Two-sided p by inverting the bootstrap distribution about zero.
    frac_le0 = float(np.mean(diffs <= 0.0))
    p = 2.0 * min(frac_le0, 1.0 - frac_le0)
    return float(point), float(lo), float(hi), float(min(p, 1.0))


def cluster_bootstrap_mean_diff(instance_ids, metric_a, metric_b,
                                n_boot: int = 10000, alpha: float = 0.05,
                                seed: int = 42):
    """Cluster bootstrap CI for mean(metric_a) - mean(metric_b), paired."""
    instance_ids = np.asarray(instance_ids)
    a = np.asarray(metric_a, dtype=float)
    b = np.asarray(metric_b, dtype=float)
    clusters, inverse = np.unique(instance_ids, return_inverse=True)
    rows_by_cluster = [np.where(inverse == c)[0] for c in range(len(clusters))]
    n_clusters = len(clusters)

    point = float(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for t in range(n_boot):
        pick = rng.integers(0, n_clusters, n_clusters)
        idx = np.concatenate([rows_by_cluster[c] for c in pick])
        diffs[t] = a[idx].mean() - b[idx].mean()
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    frac_le0 = float(np.mean(diffs <= 0.0))
    p = 2.0 * min(frac_le0, 1.0 - frac_le0)
    return point, float(lo), float(hi), float(min(p, 1.0))


# ======================================================================
# 4. Loading and reconciliation
# ======================================================================
def load_results(path):
    """Read the long-format CSV described at the top of this file."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path} is empty")
    missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    for r in rows:
        r["seed"] = int(r["seed"])
        r["render_idx"] = int(r["render_idx"])
        r["is_numeric"] = int(r["is_numeric"])
        r["b1_logprob"] = float(r["b1_logprob"])
    return rows


def _group(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def per_instance_table(rows, model=None, seed=None, factor_filter=None):
    """
    Collapse renderings into one record per (instance, model, seed).

    factor_filter: optional (column, level) pair restricting the render
    set to a single level of one style factor. This is how the
    library-held-fixed ablation is done without new inference.

    Returns a list of dicts with: instance_id, family, model, seed, K,
    rea, rm_correct, single_correct, b1 (mean logprob over the set).
    """
    sel = rows
    if model is not None:
        sel = [r for r in sel if r["model"] == model]
    if seed is not None:
        sel = [r for r in sel if r["seed"] == seed]
    if factor_filter is not None:
        col, level = factor_filter
        sel = [r for r in sel if r.get(col) == level]

    out = []
    for (iid, mdl, sd), grp in _group(sel, ("instance_id", "model", "seed")).items():
        grp = sorted(grp, key=lambda r: r["render_idx"])
        if len(grp) < 2:
            continue                     # REA is undefined/degenerate at K=1
        numeric = bool(grp[0]["is_numeric"])
        preds = [r["pred"] for r in grp]
        gt = grp[0]["gt"]
        if numeric:
            vals = [_as_float(p) for p in preds]
            if any(v is None for v in vals):
                # unparseable reads are treated as maximal disagreement
                rea, rm_pred = 0.0, None
            else:
                rea = rea_numeric(vals)
                rm_pred = rm_numeric(vals)
        else:
            rea = rea_categorical(preds)
            rm_pred = rm_categorical(preds)
        out.append({
            "instance_id": iid,
            "family": grp[0]["family"],
            "model": mdl,
            "seed": sd,
            "K": len(grp),
            "rea": rea,
            "rm_correct": 0 if rm_pred is None else is_correct(rm_pred, gt, numeric),
            "single_correct": is_correct(preds[0], gt, numeric),
            "b1": float(np.mean([r["b1_logprob"] for r in grp])),
        })
    return out


def summarize(records):
    """Headline numbers for one (model, seed) slice or any pooled slice."""
    if not records:
        return {}
    rea = np.array([r["rea"] for r in records])
    b1 = np.array([r["b1"] for r in records])
    rm = np.array([r["rm_correct"] for r in records])
    sg = np.array([r["single_correct"] for r in records])
    return {
        "n": len(records),
        "single_acc": float(sg.mean()),
        "rm_acc": float(rm.mean()),
        "rm_minus_single": float(rm.mean() - sg.mean()),
        "rea_auroc": auroc(rea, rm),
        "b1_auroc": auroc(b1, rm),
        "rc_auc": risk_coverage(rea, rm)[2],
    }


def reconcile(path, claimed, verbose=True):
    """
    Recompute every claimed number from the CSV and report disagreements.

    `claimed` maps (model, metric) -> value, e.g.
        {("qwen2.5-vl-7b", "single_acc"): 0.613,
         ("qwen2.5-vl-7b", "rm_acc"):     0.666,
         ("qwen2.5-vl-7b", "rea_auroc"):  0.881}

    Returns a list of (key, claimed, computed, delta) for every cell that
    differs by more than half of the last printed digit. The submitted
    draft reported two different values for several of these; run this
    against the real outputs and delete whichever table loses.
    """
    rows = load_results(path)
    models = sorted({r["model"] for r in rows})
    computed = {}
    for m in models:
        computed[m] = summarize(per_instance_table(rows, model=m))

    mismatches = []
    for (model, metric), claim in sorted(claimed.items()):
        got = computed.get(model, {}).get(metric)
        if got is None:
            mismatches.append(((model, metric), claim, None, None))
            continue
        tol = 0.5 * 10 ** (-_decimals(claim))
        if abs(got - claim) > tol:
            mismatches.append(((model, metric), claim, got, got - claim))

    if verbose:
        print("=" * 68)
        print("RECONCILIATION")
        print("=" * 68)
        for m in models:
            c = computed[m]
            print(f"  {m:22s} n={c['n']:5d}  single={c['single_acc']:.3f}  "
                  f"RM={c['rm_acc']:.3f}  REA-AUROC={c['rea_auroc']:.3f}  "
                  f"B1-AUROC={c['b1_auroc']:.3f}")
        if mismatches:
            print("\n  MISMATCHES (claimed vs recomputed):")
            for key, claim, got, delta in mismatches:
                got_s = "n/a" if got is None else f"{got:.4f}"
                d_s = "" if delta is None else f"  delta={delta:+.4f}"
                print(f"    {key}: claimed={claim}  computed={got_s}{d_s}")
        else:
            print("\n  All claimed numbers reproduce from the CSV.")
        print("=" * 68)
    return mismatches, computed


def _decimals(x) -> int:
    s = repr(float(x))
    return len(s.split(".")[1]) if "." in s else 0


# ======================================================================
# 5. Mechanism isolation: hold the plotting library fixed
# ======================================================================
def library_held_fixed(path, factor_col="f_library", verbose=True):
    """
    Recompute REA AUROC and RM accuracy on render-equivalence sets
    restricted to a single level of one style factor.

    The paper's factor attribution shows the plotting library dominates
    cross-render disagreement. If REA and RM survive with the library
    held fixed, the mechanism is sensitivity to cosmetic style broadly.
    If they collapse, the honest scope is sensitivity to the plotting
    backend, and the abstract must say so.

    Needs no new inference: it re-subsets predictions you already have.
    """
    rows = load_results(path)
    if factor_col not in rows[0]:
        raise ValueError(f"column {factor_col!r} not in CSV; cannot run the ablation")
    models = sorted({r["model"] for r in rows})
    levels = sorted({r[factor_col] for r in rows})

    results = {}
    for m in models:
        full = summarize(per_instance_table(rows, model=m))
        per_level = {}
        for lv in levels:
            recs = per_instance_table(rows, model=m, factor_filter=(factor_col, lv))
            if recs:
                per_level[lv] = summarize(recs)
        results[m] = {"all_styles": full, "held_fixed": per_level}

    if verbose:
        print("=" * 68)
        print(f"MECHANISM ISOLATION: {factor_col} held fixed")
        print("=" * 68)
        for m in models:
            f = results[m]["all_styles"]
            print(f"\n  {m}")
            print(f"    all styles          n={f['n']:5d}  "
                  f"REA-AUROC={f['rea_auroc']:.3f}  RM={f['rm_acc']:.3f}  "
                  f"RM-single={f['rm_minus_single']:+.3f}")
            for lv, s in results[m]["held_fixed"].items():
                print(f"    {factor_col}={lv:<12s} n={s['n']:5d}  "
                      f"REA-AUROC={s['rea_auroc']:.3f}  RM={s['rm_acc']:.3f}  "
                      f"RM-single={s['rm_minus_single']:+.3f}")
        print("\n  Read: if REA-AUROC and RM-single hold up within each level,")
        print("  the effect is not carried by the backend switch alone.")
        print("=" * 68)
    return results


# ======================================================================
# 6. Does REA add anything on top of token log-probability?
# ======================================================================
def _rankit(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(1, len(x) + 1)
    return r / len(x)


def combine_rea_b1(records, n_folds: int = 5, seed: int = 42, verbose=True):
    """
    Cross-validated AUROC of a rank-average of REA and B1, against each
    part alone. Folds are split over INSTANCES, not rows.

    REA converges to concentration, not correctness (Proposition 1), so it
    may complement a token log-probability that carries evidence. This
    is the cheapest test of that prediction and needs no new inference.
    """
    if not records:
        return {}
    iids = np.array([r["instance_id"] for r in records])
    rea = np.array([r["rea"] for r in records], dtype=float)
    b1 = np.array([r["b1"] for r in records], dtype=float)
    y = np.array([r["rm_correct"] for r in records], dtype=int)

    uniq = np.unique(iids)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    folds = np.array_split(uniq, n_folds)

    auc_rea, auc_b1, auc_mix = [], [], []
    for f in folds:
        te = np.isin(iids, f)
        if te.sum() == 0 or len(np.unique(y[te])) < 2:
            continue
        mix = 0.5 * _rankit(rea[te]) + 0.5 * _rankit(b1[te])
        auc_rea.append(auroc(rea[te], y[te]))
        auc_b1.append(auroc(b1[te], y[te]))
        auc_mix.append(auroc(mix, y[te]))

    out = {
        "auroc_rea": float(np.mean(auc_rea)) if auc_rea else float("nan"),
        "auroc_b1": float(np.mean(auc_b1)) if auc_b1 else float("nan"),
        "auroc_combined": float(np.mean(auc_mix)) if auc_mix else float("nan"),
        "n_folds_used": len(auc_mix),
    }
    if verbose:
        print(f"  REA alone      : {out['auroc_rea']:.3f}")
        print(f"  B1 alone       : {out['auroc_b1']:.3f}")
        print(f"  rank-average   : {out['auroc_combined']:.3f}  "
              f"({out['n_folds_used']} folds)")
    return out


# ======================================================================
# 7. Synthetic smoke test
# ======================================================================
def _simulate(n_items=1500, K=8, n_classes=4, seed=1, bias_frac=0.0):
    """
    Draw per-instance answer distributions and sample K renderings i.i.d.
    A `bias_frac` fraction of instances are given a WRONG mode with high
    concentration, the L=1 case of Proposition 2.
    """
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, n_classes, n_items)
    answers = np.empty((n_items, K), dtype=int)
    biased = rng.random(n_items) < bias_frac
    for i in range(n_items):
        if biased[i]:
            wrong = (truth[i] + 1) % n_classes
            answers[i] = np.where(rng.random(K) < 0.9, wrong, truth[i])
        else:
            d = rng.uniform(0.0, 0.7)          # per-rendering error rate
            ans = np.full(K, truth[i])
            flip = rng.random(K) < d
            for k in range(K):
                if flip[k]:
                    ans[k] = (truth[i] + rng.integers(1, n_classes)) % n_classes
            answers[i] = ans
    return answers, truth, biased


def _smoke_test():
    print("=" * 68)
    print("SMOKE TEST (synthetic; code sanity check, NOT a paper result)")
    print("=" * 68)

    # -- Regime A: pure dispersion, no bias. RM should beat single. -----
    ans, truth, _ = _simulate(bias_frac=0.0)
    n = len(truth)
    single = (ans[:, 0] == truth).astype(int)
    rm = np.array([int(rm_categorical(ans[i]) == str(truth[i])) for i in range(n)])
    rea = np.array([rea_categorical(ans[i]) for i in range(n)])
    sets = [ans[i].tolist() for i in range(n)]

    print("\n[Regime A: dispersion only]")
    print(f"  single accuracy      : {single.mean():.3f}")
    print(f"  RER (style-averaged) : {render_equivalence_robustness(sets, truth.tolist()):.3f}")
    print(f"  RFR (instability)    : {render_flip_rate(sets):.3f}")
    print(f"  RM accuracy          : {rm.mean():.3f}   "
          f"RM >= single: {'OK' if rm.mean() >= single.mean() else 'CHECK'}")
    a = auroc(rea, rm)
    print(f"  AUROC(REA -> correct): {a:.3f}   expect > 0.5: {'OK' if a > 0.5 else 'CHECK'}")
    print(f"  risk-coverage AUC    : {risk_coverage(rea, rm)[2]:.3f} (lower better)")
    print(f"  ECE(REA)             : {ece(rea, rm, 8):.3f}")
    b01, b10, chi2 = mcnemar(single, rm)
    print(f"  McNemar single vs RM : b01={b01} b10={b10} chi2={chi2:.2f} "
          f"({'sig@0.05' if chi2 > 3.84 else 'n.s.'})")

    # -- Regime B: concentration decoupled from correctness. ------------
    # Proposition 2 at L=1 made concrete: REA stays HIGH while RM is WRONG.
    ansB, truthB, biased = _simulate(n_items=800, bias_frac=1.0, seed=2)
    reaB = np.array([rea_categorical(ansB[i]) for i in range(len(truthB))])
    rmB = np.array([int(rm_categorical(ansB[i]) == str(truthB[i]))
                    for i in range(len(truthB))])
    print("\n[Regime B: high concentration, wrong mode -- Proposition 2, L=1]")
    print(f"  mean REA (agreement) : {reaB.mean():.3f}  (HIGH)")
    print(f"  RM accuracy          : {rmB.mean():.3f}  (LOW)")
    print("  -> agreement is high and the answer is wrong; more renderings do not fix this.")

    # -- Coupling check: pi independent of Z gives AUROC ~ 0.5. --------
    rng = np.random.default_rng(7)
    pi = rng.uniform(0.5, 1.0, 4000)
    z = rng.integers(0, 2, 4000)          # correctness independent of pi
    a_indep = auroc(pi, z)
    print(f"\n[Coupling (Definition 2): concentration independent of correctness]")
    print(f"  AUROC = {a_indep:.3f}   expect ~0.50: "
          f"{'OK' if abs(a_indep - 0.5) < 0.05 else 'CHECK'}")

    # -- Cluster bootstrap: interval must be WIDER than the naive one. ---
    m = 3                                  # models sharing an instance set
    iids = np.repeat(np.arange(600), m)
    base = rng.normal(size=600)
    sa = np.repeat(base, m) + rng.normal(scale=0.25, size=600 * m)
    sb = np.repeat(base, m) + rng.normal(scale=0.25, size=600 * m) - 0.15
    yy = (np.repeat(base, m) + rng.normal(scale=0.5, size=600 * m) > 0).astype(int)
    _, lo_c, hi_c, _ = cluster_bootstrap_auroc_diff(iids, sa, sb, yy, n_boot=400)
    _, lo_n, hi_n, _ = cluster_bootstrap_auroc_diff(
        np.arange(len(yy)), sa, sb, yy, n_boot=400)   # every row its own cluster
    print(f"\n[Cluster bootstrap vs naive row bootstrap]")
    print(f"  clustered by instance : [{lo_c:+.4f}, {hi_c:+.4f}]  width={hi_c-lo_c:.4f}")
    print(f"  rows as independent   : [{lo_n:+.4f}, {hi_n:+.4f}]  width={hi_n-lo_n:.4f}")
    print(f"  clustered interval wider: "
          f"{'OK' if (hi_c - lo_c) > (hi_n - lo_n) else 'CHECK'}")
    print("  -> this is why the pooled comparison must not resample rows.")

    print("\n" + "=" * 68)
    print("Regime A checks RM >= single. Regime B and the AUROC check")
    print("illustrate Proposition 2 and the coupling. The bootstrap check shows why pooling over")
    print("instance-model pairs understates uncertainty.")
    print("Real numbers come from reconcile() on your results CSV.")
    print("=" * 68)


if __name__ == "__main__":
    _smoke_test()
