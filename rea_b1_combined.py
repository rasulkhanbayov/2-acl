#!/usr/bin/env python3
"""
rea_b1_combined.py — cross-validated logistic combination of REA and B1
(mean token log-probability), per model, on the replicated pool.

Both signals are z-scored on each training fold before fitting.
NOTE (release): main() scores against the earlier single_acc > 0.5 target and uses a 3-fold,
300-replicate refit bootstrap. The paper's numbers use RM correctness and the 5-fold,
2000-replicate refit of analysis/audit_open_items.py (part E4). 5-fold CV, folds drawn
by instance cluster (instantiation:instance_id) so no instance's own render
set leaks between train and test. Plain-numpy logistic regression (no
sklearn/scipy available in this environment): gradient descent on the
cross-entropy loss, L2-regularized.
"""
import json

import numpy as np

from rendereq_metrics import auroc

DATASETS = ["v4", "v5", "v6"]
N_FOLDS = 5
SEED = 42
L2 = 1e-3
LR = 0.5
N_ITERS = 800


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_model_data(model):
    rea, b1, correct, clusters = [], [], [], []
    for ds in DATASETS:
        for r in load_jsonl(f"results/{ds}_{model}/seed0_scored_full.jsonl"):
            if r.get("rea") is None or r.get("single_acc") is None or r.get("mean_token_logprob") is None:
                continue
            rea.append(r["rea"])
            b1.append(r["mean_token_logprob"])
            correct.append(float(r["single_acc"] > 0.5))
            clusters.append(f"{ds}:{r['instance_id']}")
    return np.array(rea), np.array(b1), np.array(correct), np.array(clusters)


def zscore(x, mean=None, std=None):
    if mean is None:
        mean, std = x.mean(), x.std()
    return (x - mean) / (std + 1e-12), mean, std


def fit_logistic(X, y, l2=L2, lr=LR, n_iters=N_ITERS):
    """X: (n,2), y: (n,). Returns weights (3,) incl. intercept."""
    n = X.shape[0]
    Xb = np.column_stack([np.ones(n), X])
    w = np.zeros(Xb.shape[1])
    for _ in range(n_iters):
        z = Xb @ w
        p = 1 / (1 + np.exp(-z))
        grad = Xb.T @ (p - y) / n + l2 * np.concatenate([[0], w[1:]])
        w -= lr * grad
    return w


def predict_logistic(X, w):
    n = X.shape[0]
    Xb = np.column_stack([np.ones(n), X])
    z = Xb @ w
    return 1 / (1 + np.exp(-z))


def cv_auroc(rea, b1, correct, clusters, n_folds=N_FOLDS, seed=SEED):
    rng = np.random.default_rng(seed)
    unique_clusters = np.unique(clusters)
    rng.shuffle(unique_clusters)
    folds = np.array_split(unique_clusters, n_folds)

    preds = np.zeros(len(correct))
    for i, fold in enumerate(folds):
        test_mask = np.isin(clusters, fold)
        train_mask = ~test_mask

        rea_tr, rea_mean, rea_std = zscore(rea[train_mask])
        b1_tr, b1_mean, b1_std = zscore(b1[train_mask])
        X_tr = np.column_stack([rea_tr, b1_tr])
        y_tr = correct[train_mask]

        w = fit_logistic(X_tr, y_tr)

        rea_te, _, _ = zscore(rea[test_mask], rea_mean, rea_std)
        b1_te, _, _ = zscore(b1[test_mask], b1_mean, b1_std)
        X_te = np.column_stack([rea_te, b1_te])
        preds[test_mask] = predict_logistic(X_te, w)

    return auroc(preds, correct), preds


def cluster_bootstrap_gain(rea, b1, correct, clusters, n_boot=300, seed=SEED):
    """Bootstrap CI for AUROC(combined) - AUROC(B1 alone), resampling clusters.
    Refits the CV combination inside each bootstrap replicate."""
    rng = np.random.default_rng(seed)
    unique = np.unique(clusters)
    idx_by_cluster = {u: np.where(clusters == u)[0] for u in unique}
    gains = []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idxs = np.concatenate([idx_by_cluster[u] for u in sampled])
        r_b, b_b, c_b, cl_b = rea[idxs], b1[idxs], correct[idxs], clusters[idxs]
        if len(set(c_b)) < 2:
            continue
        auc_b1_b = auroc(b_b, c_b)
        auc_comb_b, _ = cv_auroc(r_b, b_b, c_b, cl_b, n_folds=3, seed=int(rng.integers(0, 1_000_000)))
        gains.append(auc_comb_b - auc_b1_b)
    gains = np.array(gains)
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    for model in ["7b", "3b", "internvl"]:
        rea, b1, correct, clusters = load_model_data(model)
        auc_rea = auroc(rea, correct)
        auc_b1 = auroc(b1, correct)
        auc_combined, preds = cv_auroc(rea, b1, correct, clusters)
        gain = auc_combined - auc_b1
        lo, hi = cluster_bootstrap_gain(rea, b1, correct, clusters)

        print(f"{model}: N={len(rea)}")
        print(f"  REA alone:      {auc_rea:.3f}")
        print(f"  B1 alone:       {auc_b1:.3f}")
        print(f"  REA+B1 (5-fold CV logistic): {auc_combined:.3f}")
        print(f"  gain over B1 alone: {gain:+.3f}  CI=[{lo:+.3f},{hi:+.3f}]")
        print()


if __name__ == "__main__":
    main()
