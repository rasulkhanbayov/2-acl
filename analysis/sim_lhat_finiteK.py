"""Finite-K check for the concentrated share (2026-12-13). If a model's wrong mass were split
evenly over m >= 2 wrong answers (L = m), how often would a wrong-mode render set show L-hat = 1, i.e. only
one distinct wrong answer among its K answers? First-seen tie-breaking as in the paper. CPU, seed 0."""
# Share of wrong-mode render sets with L-hat = 1 when errors are truly diffuse (wrong mass split
# evenly over m wrong answers, so L = m). Mode with first-seen tie-breaking, as in the paper.
import numpy as np
rng = np.random.default_rng(0)
def share(p, m, K, n=200000):
    probs = np.r_[p, np.full(m, (1 - p) / m)]
    draws = rng.choice(m + 1, size=(n, K), p=probs)      # 0 = correct answer
    wm = l1 = 0
    for row in draws:
        c = np.bincount(row, minlength=m + 1)
        top = c.max(); cands = set(np.flatnonzero(c == top))
        mode = next(x for x in row if x in cands)        # first-seen tie-break
        if mode == 0:
            continue
        wm += 1
        l1 += int((c[1:] > 0).sum() == 1)                # only one distinct wrong answer
    return wm / n, (l1 / wm if wm else float("nan"))
for K in (8, 4):
    for m in (2, 3, 4):
        out = [f"p={p}: wm {share(p,m,K,40000)[0]:.2f} L1 {share(p,m,K,40000)[1]:.3f}" for p in (0.1, 0.2, 0.3, 0.4, 0.5)]
        print(f"K={K} L={m}:", " | ".join(out))
