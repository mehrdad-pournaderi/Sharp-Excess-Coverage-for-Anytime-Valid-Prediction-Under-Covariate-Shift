"""Exact inversion of the wealth when scores are tied (the implementation note of Algorithm 1).

For a mixture of constant components (c_k, lam_k, pi_k), the wealth

    W(t) = sum_k pi_k prod_i (1 + lam_k D_i^{c_k}(t)),   D_i^c(t) = alpha + c (v_i - 1) - v_i 1{S_i >= t},

is a left-continuous step function of t that jumps immediately to the right of an observed score.  The
threshold inf{t : W(t) >= 1/delta} is therefore the smallest observed score s whose RIGHT limit W(s+)
(computed with 1{S_i > s}) reaches 1/delta; testing W(s) itself is wrong.

Checks: (1) the case of 48 tied scores (v = 1, alpha = delta = 0.1, one bet 0.5), where the threshold is the
tied score and the scan of W at the observed scores returns +infinity; (2) agreement of the exact scan with a
brute-force evaluation between the distinct scores on random samples with many ties.
Usage: python code/check_ties.py
"""
import numpy as np


def log_wealth(t, S, v, comps, alpha, right=False):
    ind = (S > t) if right else (S >= t)
    lw = np.array([np.log(pi) + np.sum(np.log1p(lam * (alpha + c * (v - 1) - v * ind))) for c, lam, pi in comps])
    return lw.max() + np.log(np.exp(lw - lw.max()).sum())


def threshold_exact(S, v, comps, alpha, delta):
    """inf{t : W(t) >= 1/delta}: right limits at the distinct scores, tied scores processed together."""
    thr = np.log(1 / delta)
    if log_wealth(-np.inf, S, v, comps, alpha) >= thr:
        return -np.inf
    for s in np.unique(S):
        if log_wealth(s, S, v, comps, alpha, right=True) >= thr:
            return s
    return np.inf


def threshold_at_scores(S, v, comps, alpha, delta):
    """The incorrect scan: the first observed score s with W(s) >= 1/delta."""
    thr = np.log(1 / delta)
    for s in np.unique(S):
        if log_wealth(s, S, v, comps, alpha) >= thr:
            return s
    return np.inf


def threshold_brute(S, v, comps, alpha, delta):
    """W is constant on (s_j, s_{j+1}]: evaluate it strictly between the distinct scores and beyond them."""
    thr = np.log(1 / delta)
    u = np.unique(S)
    if log_wealth(u[0] - 1.0, S, v, comps, alpha) >= thr:
        return -np.inf
    pts = np.concatenate([(u[:-1] + u[1:]) / 2, [u[-1] + 1.0]])
    for s, t in zip(u, pts):
        if log_wealth(t, S, v, comps, alpha) >= thr:
            return s
    return np.inf


if __name__ == "__main__":
    # (1) 48 tied scores
    S, v, comps = np.full(48, 1.0), np.ones(48), [(0.1, 0.5, 1.0)]
    print("wealth at the tied score: %.3e; immediately to its right: %.4f; boundary 1/delta = 10"
          % (np.exp(log_wealth(1.0, S, v, comps, 0.1)), np.exp(log_wealth(1.0, S, v, comps, 0.1, right=True))))
    te, ts = threshold_exact(S, v, comps, 0.1, 0.1), threshold_at_scores(S, v, comps, 0.1, 0.1)
    print("exact threshold:", te, "| scan of W at the observed scores:", ts)
    assert te == 1.0 and ts == np.inf

    # (2) random samples with many ties, two-valued weights (B = 21), a mixture of bets below the cap
    rng = np.random.default_rng(5)
    alpha, delta, vA, pA = 0.05, 0.05, 21.0, 5e-4 * 40          # a larger subgroup, so that both weights occur
    v0 = (1 - vA * pA) / (1 - pA)
    r = lambda c: c + vA * max(1 - c, 0.0) - alpha
    comps = [(c, f / r(c), 1 / 12) for c in (0.05, 0.5, 1.0, 1.5) for f in (0.05, 0.3, 0.9)]
    n_diff, n_naive_diff, n = 0, 0, 300
    for _ in range(n):
        m = int(rng.integers(200, 3000))
        isA = rng.random(m) < pA
        vv = np.where(isA, vA, v0)
        S = np.round(rng.random(m) + isA * rng.random(m), 2)     # scores on a grid of 0.01: many ties
        a, b, c = threshold_exact(S, vv, comps, alpha, delta), threshold_brute(S, vv, comps, alpha, delta), \
            threshold_at_scores(S, vv, comps, alpha, delta)
        n_diff += a != b
        n_naive_diff += a != c
    print(f"random samples: exact scan and brute force differ on {n_diff} of {n};",
          f"the scan at the observed scores differs from the exact threshold on {n_naive_diff} of {n}")
    assert n_diff == 0
