#!/usr/bin/env python3
"""
analyze_e2.py — E2: render marginalization vs response self-consistency at matched budget.

Compares at K=8 inference budget:
  - single-render acc   (1 render, greedy)
  - RM acc              (K=8 renders, majority vote)
  - SC acc              (K=8 responses at fixed render 0, temperature=0.7, majority vote)

Loads ground truth from manifest (offline scoring; this script is the only place
ground truth is accessed for E2). Uses the same correctness logic as score_predictions.py.

Usage:
    python3 analyze_e2.py \
        --scored    /ephemeral/results/v2_qwen7b_e1_scored.jsonl \
        --baselines /ephemeral/results/v2_qwen7b_baselines_seed0.jsonl \
        --manifest  /ephemeral/rendeq_data_v2/manifest.jsonl
"""
from __future__ import annotations
import argparse, json
import numpy as np
from collections import Counter, defaultdict

UNPARSEABLE = "__UNPARSEABLE__"
TAU = 0.05


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_answer_key(manifest_path):
    key = {}
    with open(manifest_path) as f:
        for line in f:
            rec = json.loads(line)
            key[rec["instance_id"]] = rec["answer"]
    return key


def is_correct(parsed, truth_value, answer_type):
    if parsed == UNPARSEABLE or parsed is None:
        return None
    if answer_type == "categorical":
        return str(parsed).strip().lower() == str(truth_value).strip().lower()
    else:
        try:
            p = float(str(parsed).replace(",", ""))
            t = float(truth_value)
            if abs(t) < 1e-9:
                return abs(p - t) < 1e-6
            return abs(p - t) / abs(t) <= TAU
        except (ValueError, TypeError):
            return None


def majority_vote(answers, truth_value, answer_type):
    """Return correctness of majority-vote answer (None if no parseable answers)."""
    valid = [a for a in answers if a != UNPARSEABLE and a is not None]
    if not valid:
        return None
    # Mode
    if answer_type == "categorical":
        mode = Counter(str(a).strip().lower() for a in valid).most_common(1)[0][0]
        return str(truth_value).strip().lower() == mode
    else:
        # Numeric: use mode if repeated, else median of valid floats
        try:
            floats = [float(str(a).replace(",", "")) for a in valid]
        except (ValueError, TypeError):
            return None
        counts = Counter(floats)
        mode_val, mode_cnt = counts.most_common(1)[0]
        if mode_cnt > 1:
            pred = mode_val
        else:
            pred = float(np.median(floats))
        t = float(truth_value)
        if abs(t) < 1e-9:
            return abs(pred - t) < 1e-6
        return abs(pred - t) / abs(t) <= TAU


def bootstrap_ci_diff(correct_a, correct_b, n_boot=10000, seed=42):
    """Bootstrap 95% CI for mean(A) - mean(B) (paired)."""
    rng = np.random.RandomState(seed)
    a = np.array(correct_a, dtype=float)
    b = np.array(correct_b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        diffs.append(a[idx].mean() - b[idx].mean())
    diffs = np.array(diffs)
    obs = float(a.mean() - b.mean())
    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    p = float(np.mean(diffs <= 0))
    return obs, ci_lo, ci_hi, p, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored",    required=True, help="scored_all.jsonl from score_predictions.py")
    ap.add_argument("--baselines", required=True, help="baselines_seed0.jsonl from rendereq_baselines.py")
    ap.add_argument("--manifest",  required=True, help="manifest.jsonl (answer key)")
    args = ap.parse_args()

    answer_key = load_answer_key(args.manifest)
    scored = load_jsonl(args.scored)
    baselines = {r["instance_id"]: r for r in load_jsonl(args.baselines)}

    # Aggregate scored records by instance (multiple seeds → average single_acc, take rm_correct)
    by_inst = defaultdict(list)
    for r in scored:
        by_inst[r["instance_id"]].append(r)

    results = []
    n_missing_bl = 0
    n_missing_ans = 0

    for iid, recs in by_inst.items():
        if iid not in answer_key:
            n_missing_ans += 1
            continue
        if iid not in baselines:
            n_missing_bl += 1
            continue

        ans = answer_key[iid]
        bl = baselines[iid]
        answer_type = ans.get("type", recs[0].get("answer_type", "categorical"))
        truth = ans["value"]
        family = recs[0]["family"]

        # Single-render acc: mean over seeds (each seed = mean over K renders)
        single_acc = float(np.mean([r["single_acc"] for r in recs]))

        # RM acc: majority vote over K renders (take from scored record)
        rm_correct_vals = [r.get("rm_correct") for r in recs if r.get("rm_correct") is not None]
        rm_acc = float(np.mean(rm_correct_vals)) if rm_correct_vals else None

        # SC acc: majority vote over K=8 sampled responses (b3_answers)
        sc_answers = bl.get("b3_answers", [])
        sc_acc_val = majority_vote(sc_answers, truth, answer_type)
        sc_acc = float(sc_acc_val) if sc_acc_val is not None else None

        results.append({
            "instance_id": iid,
            "family": family,
            "answer_type": answer_type,
            "single_acc": single_acc,
            "rm_acc": rm_acc,
            "sc_acc": sc_acc,
        })

    n = len(results)
    print(f"[E2] {n} instances ({n_missing_bl} missing baselines, {n_missing_ans} missing answer key)")

    single = np.array([r["single_acc"] for r in results])
    rm     = np.array([r["rm_acc"]     if r["rm_acc"]  is not None else float("nan") for r in results])
    sc     = np.array([r["sc_acc"]     if r["sc_acc"]  is not None else float("nan") for r in results])

    valid_rm = np.isfinite(rm)
    valid_sc = np.isfinite(sc)

    print(f"\n=== E2: ACCURACY AT MATCHED K=8 BUDGET ===")
    print(f"  Single-render acc   : {np.mean(single):.3f}")
    print(f"  RM acc (K=8 renders): {np.nanmean(rm):.3f}  (n={valid_rm.sum()})")
    print(f"  SC acc (K=8 samples): {np.nanmean(sc):.3f}  (n={valid_sc.sum()})")

    # RM vs single
    rm_vs_single = rm[valid_rm] - single[valid_rm]
    obs_rm, ci_lo_rm, ci_hi_rm, p_rm, n_rm = bootstrap_ci_diff(
        rm[valid_rm].tolist(), single[valid_rm].tolist()
    )
    print(f"\n  RM - single  : {obs_rm:+.3f}  95% CI [{ci_lo_rm:+.3f}, {ci_hi_rm:+.3f}]  p={p_rm:.3f}  n={n_rm}")
    if ci_lo_rm > 0:
        print("    [WIN] RM significantly beats single-render")
    elif obs_rm > 0:
        print("    [DIR] RM positive but CI overlaps zero")

    # RM vs SC (the key E2 comparison)
    both = valid_rm & valid_sc
    obs_e2, ci_lo_e2, ci_hi_e2, p_e2, n_e2 = bootstrap_ci_diff(
        rm[both].tolist(), sc[both].tolist()
    )
    print(f"  RM - SC      : {obs_e2:+.3f}  95% CI [{ci_lo_e2:+.3f}, {ci_hi_e2:+.3f}]  p={p_e2:.3f}  n={n_e2}")
    if ci_lo_e2 > 0:
        print("    [WIN] RM significantly beats SC at matched budget")
    elif obs_e2 > 0:
        print("    [DIR] RM > SC but CI overlaps zero")
    elif ci_hi_e2 < 0:
        print("    [FAIL] SC beats RM — E2 claim not supported")
    else:
        print("    [TIE] RM ≈ SC within noise")

    # SC vs single
    obs_sc, ci_lo_sc, ci_hi_sc, p_sc, n_sc = bootstrap_ci_diff(
        sc[both].tolist(), single[both].tolist()
    )
    print(f"  SC - single  : {obs_sc:+.3f}  95% CI [{ci_lo_sc:+.3f}, {ci_hi_sc:+.3f}]  p={p_sc:.3f}  n={n_sc}")

    # Per-family breakdown
    print(f"\n=== PER-FAMILY E2 BREAKDOWN ===")
    families = sorted(set(r["family"] for r in results))
    print(f"  {'Family':15s} {'n':>4} {'single':>7} {'RM':>7} {'SC':>7} {'RM-SC':>7} {'RM-sgl':>7}")
    print("  " + "-" * 65)
    for fam in families:
        recs_f = [r for r in results if r["family"] == fam]
        n_f = len(recs_f)
        s_f  = np.mean([r["single_acc"] for r in recs_f])
        rm_f = np.nanmean([r["rm_acc"] if r["rm_acc"] is not None else float("nan") for r in recs_f])
        sc_f = np.nanmean([r["sc_acc"] if r["sc_acc"] is not None else float("nan") for r in recs_f])
        rm_sc  = rm_f - sc_f
        rm_sgl = rm_f - s_f
        print(f"  {fam:15s} {n_f:>4} {s_f:>7.3f} {rm_f:>7.3f} {sc_f:>7.3f} {rm_sc:>+7.3f} {rm_sgl:>+7.3f}")

    # McNemar test RM vs SC
    print(f"\n=== McNEMAR TEST (RM vs SC, paired) ===")
    from scipy.stats import chi2
    rm_right_sc_wrong = sum(
        1 for r in results
        if r["rm_acc"] is not None and r["sc_acc"] is not None
        and r["rm_acc"] > 0.5 and r["sc_acc"] <= 0.5
    )
    rm_wrong_sc_right = sum(
        1 for r in results
        if r["rm_acc"] is not None and r["sc_acc"] is not None
        and r["rm_acc"] <= 0.5 and r["sc_acc"] > 0.5
    )
    b, c = rm_right_sc_wrong, rm_wrong_sc_right
    if b + c > 0:
        chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)
        p_mcnemar = 1 - chi2.cdf(chi2_stat, df=1)
        print(f"  RM correct / SC wrong : {b}")
        print(f"  SC correct / RM wrong : {c}")
        print(f"  McNemar chi2={chi2_stat:.3f}  p={p_mcnemar:.4f}")
    else:
        print("  No discordant pairs found.")

    print(f"\n=== SUMMARY ===")
    print(f"  single={np.mean(single):.3f}  RM={np.nanmean(rm):.3f} ({obs_rm:+.3f} vs single)  "
          f"SC={np.nanmean(sc):.3f} ({obs_sc:+.3f} vs single)")
    print(f"  RM vs SC: {obs_e2:+.3f}  CI=[{ci_lo_e2:+.3f},{ci_hi_e2:+.3f}]")


if __name__ == "__main__":
    main()
