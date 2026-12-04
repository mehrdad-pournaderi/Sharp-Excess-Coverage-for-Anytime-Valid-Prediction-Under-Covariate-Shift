"""Exact inversion of the wealth when scores are tied (the implementation note of Algorithm 1).

For a mixture of constant components (c_k, lam_k, pi_k), the wealth

    W(t) = sum_k pi_k prod_i (1 + lam_k D_i^{c_k}(t)),   D_i^c(t) = alpha + c (v_i - 1) - v_i 1{S_i >= t},

is a left-continuous step function of t that jumps immediately to the right of an observed score.  The
threshold inf{t : W(t) >= 1/delta} is therefore the smallest observed score s whose RIGHT limit W(s+)
(computed with 1{S_i > s}) reaches 1/delta; testing W(s) itself is wrong.

Checks: (1) the case of 48 tied scores (v = 1, alpha = delta = 0.1, one bet 0.5), where the threshold is the
tied score and the scan of W at the observed scores returns +infinity; (2) agreement of the exact scan with a
brute-force evaluation between the distinct scores on random samples with many ties.

The routines of the UCI experiment (sim_uci.py) are then tested themselves: (3) a pool in which the wealth
crosses only above the largest score, where the threshold is that score and not +infinity; (4) agreement of
the experiment's inversion with the exact scan on random pools with tied scores; (5) agreement of the
experiment's plug-in coefficient with its definition, Cov(v, v 1{S >= q_hat}) / Var(v) with q_hat the weighted
empirical quantile, when several pool points are tied at q_hat.
The last two checks go through the routine that the experiment itself runs on every stream (stream_runner):
(6) a stream whose draws all sit at the lowest of ten pool scores, where the threshold is that score (a scan
that starts higher in the range, as in an earlier version, returns a larger one); (7) agreement with the exact
scan on random pools whose streams are drawn from the lower part of the range.
Usage: python code/check_ties.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_uci  # noqa: E402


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


def threshold_experiment(S, v, cnt, comps, delta):
    """Threshold of the UCI experiment's inversion for the sorted pool (S, v) observed with multiplicities cnt."""
    a = sim_uci.alpha
    cand, split, FQ_at = sim_uci.scan_candidates(S, np.cumsum(v / len(S)))
    cs = np.array([c for c, _, _ in comps]); lams = np.array([l for _, l, _ in comps]); pis = np.array([w for _, _, w in comps])
    base = a + cs[:, None] * (v[None, :] - 1)
    lw = np.log(pis)[:, None] + sim_uci.wealth_increment(np.log1p(lams[:, None] * base), np.log1p(lams[:, None] * (base - v[None, :])),
                                                         cnt.astype(float), split)
    mix = lw.max(0) + np.log(np.exp(lw - lw.max(0)).sum(0))
    return sim_uci.first_crossing(mix, np.log(1 / delta), cand, FQ_at)[1]


def coefficient_by_definition(S, v, clip):
    """Clipped Cov(v, v 1{S >= q_hat}) / Var(v) on a sample; q_hat = max{s : sum of v over S >= s exceeds alpha sum v}."""
    u = np.unique(S)
    tail = np.array([v[S >= s].sum() for s in u])
    q_hat = u[np.nonzero(tail > sim_uci.alpha * v.sum())[0][-1]]
    y = v * (S >= q_hat)
    return float(np.clip((np.mean(v * y) - v.mean() * y.mean()) / (np.mean(v ** 2) - v.mean() ** 2), -clip, clip))


def coefficient_row_slice(C, v, S, clip):
    """The earlier update, which started the tail at the pool row that defines q_hat and so could split a tie."""
    a = C.sum(); n = len(S); wv = C * v
    kk = int(np.searchsorted(np.cumsum(wv[::-1]), sim_uci.alpha * wv.sum(), side="right")) + 1
    top = np.zeros(n); top[n - kk:] = 1.0
    mv, mv2 = (C @ v) / a, (C @ v ** 2) / a
    return float(np.clip(((C @ (v ** 2 * top)) / a - mv * (C @ (v * top)) / a) / (mv2 - mv * mv), -clip, clip))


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

    # (3) the experiment's inversion: a crossing only above the largest pool score certifies that score
    a_, d_ = sim_uci.alpha, sim_uci.delta
    pool_S, pool_v, cnt = np.array([1.0, 2.0, 3.0]), np.ones(3), np.array([0, 0, 62])
    comps = [(a_, 0.5, 1.0)]
    t3 = threshold_experiment(pool_S, pool_v, cnt, comps, d_)
    e3 = threshold_exact(np.repeat(pool_S, cnt), np.repeat(pool_v, cnt), comps, a_, d_)
    print("62 observations at the largest pool score: threshold of the experiment's routine:", t3, "| exact:", e3)
    assert t3 == 3.0 and e3 == 3.0

    # (4) the experiment's inversion against the exact scan on random pools with tied scores
    rng = np.random.default_rng(6)
    n_diff, n_top, n = 0, 0, 300
    for _ in range(n):
        npool = int(rng.integers(20, 200))
        pool_v = np.exp(rng.normal(0, 1.0, npool)); pool_v /= pool_v.mean()
        pool_S = np.sort(np.round(rng.random(npool), 1 if rng.random() < 0.5 else 2))
        Bmax = pool_v.max()
        r = lambda c: c - a_ + (1 - c) * (Bmax if c <= 1 else 0.0)
        comps = [(c, f / r(c), 1 / 9) for c in (a_, 0.5, 1.0) for f in (0.1, 0.4, 0.9)]
        cnt = np.bincount(rng.integers(0, npool, size=int(rng.integers(50, 4000))), minlength=npool)
        te = threshold_experiment(pool_S, pool_v, cnt, comps, d_)
        tx = threshold_exact(np.repeat(pool_S, cnt), np.repeat(pool_v, cnt), comps, a_, d_)
        n_diff += te != tx
        n_top += te == pool_S[-1]
    print(f"random pools with ties: the experiment's inversion and the exact scan differ on {n_diff} of {n}",
          f"(the largest pool score is the threshold on {n_top})")
    assert n_diff == 0

    # (5) the experiment's plug-in coefficient with pool points tied at the empirical quantile
    worst, n_slice = 0.0, 0
    for _ in range(n):
        npool = int(rng.integers(20, 200))
        pool_v = np.exp(rng.normal(0, 1.0, npool)); pool_v /= pool_v.mean()
        pool_S = np.sort(np.round(rng.random(npool), 1))                    # eleven distinct scores: the quantile is tied
        cnt = np.bincount(rng.integers(0, npool, size=int(rng.integers(200, 4000))), minlength=npool).astype(float)
        c_exp = sim_uci.plugin_coefficient(cnt, pool_v, pool_S)
        c_def = coefficient_by_definition(np.repeat(pool_S, cnt.astype(int)), np.repeat(pool_v, cnt.astype(int)), sim_uci.CLIP)
        worst = max(worst, abs(c_exp - c_def))
        n_slice += abs(coefficient_row_slice(cnt, pool_v, pool_S, sim_uci.CLIP) - c_def) > 1e-9
    print(f"tied quantile: the experiment's coefficient differs from its definition by at most {worst:.1e} on {n} pools;",
          f"a row slice that splits the tie differs on {n_slice} of {n}")
    assert worst < 1e-9

    # (6) the experiment's per-stream routine scans the whole range of the scores.  Ten pool scores 1, ..., 10 with
    #     weights 1 (eight times), 0.9 and 1.1; all 1,000 draws are at score 1.  The wealth crosses immediately to
    #     the right of 1, so the threshold is 1.  (Such a stream has probability 10^-1000 under the pool law: the
    #     example tests the inversion, not the coverage.)
    def rule_components(Bmax, vmin):
        """Algorithm 1 on a stream that is processed in one batch: the plug-in coefficient is alpha throughout."""
        lam, w = sim_uci.robbins_grid(1 / (2 * (1 - a_)), 1e-5)
        cs = [(a_, min(l, 1 / (2 * float(sim_uci.r_cap(a_, a_, Bmax)))), x / 2) for l, x in zip(lam, w)]
        dw = (np.arange(30) + 1.0) ** -1.4
        dw /= dw.sum()
        cs += [(c, 0.95 * 1.3 ** (-j) / float(sim_uci.r_V(c, a_, Bmax, vmin)), x / (2 * len(sim_uci.CS_DENSE)))
               for c in sim_uci.CS_DENSE for j, x in enumerate(dw)]
        return cs, list(zip(lam, w))

    pool_S, pool_v = np.arange(1.0, 11.0), np.array([1.0] * 8 + [0.9, 1.1])
    FQc = np.cumsum(pool_v / len(pool_S))
    Bmax, vmin = float(pool_v.max()), float(pool_v.min())
    one_stream = sim_uci.stream_runner(pool_S, pool_v, Bmax, FQc, a_, vmin)
    idx = np.zeros(1000, dtype=int)
    _, tau6 = one_stream(idx, np.ones(1000, bool), checkpoints=np.array([1000]))
    comps, _ = rule_components(Bmax, vmin)
    Sx, vx = pool_S[idx], pool_v[idx]
    e6 = threshold_exact(Sx, vx, comps, a_, d_)
    g = int(np.searchsorted(FQc, 1 - a_ - 0.2))
    earlier = pool_S[int(np.searchsorted(pool_S, pool_S[g], side="left")) - 1]      # first candidate of the earlier scan
    print("1,000 draws at the lowest of ten pool scores: log-wealth of Algorithm 1 at that score %.2f, immediately to"
          " its right %.2f, boundary %.2f" % (log_wealth(1.0, Sx, vx, comps, a_), log_wealth(1.0, Sx, vx, comps, a_, right=True),
                                             np.log(1 / d_)))
    print("   threshold of the experiment's routine:", tau6["rule"][0], "| exact:", e6,
          "| a scan that starts where F_Q = 1 - alpha - 0.2 returns", earlier)
    assert tau6["rule"][0] == 1.0 and e6 == 1.0 and earlier == 6.0

    # (7) the per-stream routine against the exact scan when the stream comes from the lower part of the range
    n_diff, n_low, n = 0, 0, 60
    for _ in range(n):
        npool = int(rng.integers(20, 200))
        pool_v = np.exp(rng.normal(0, 0.5, npool)); pool_v /= pool_v.mean()
        pool_S = np.sort(np.round(rng.random(npool), 2))
        FQc = np.cumsum(pool_v / npool)
        Bmax, vmin = float(pool_v.max()), float(pool_v.min())
        one_stream = sim_uci.stream_runner(pool_S, pool_v, Bmax, FQc, a_, vmin)
        m = int(rng.integers(200, 3000))
        idx = rng.integers(0, int(rng.integers(1, npool)) + 1, size=m)             # draws among the lowest pool scores
        keep = rng.random(m) < 0.7
        _, tau7 = one_stream(idx, keep, checkpoints=np.array([m]))
        comps, robbins = rule_components(Bmax, vmin)
        x_rule = threshold_exact(pool_S[idx], pool_v[idx], comps, a_, d_)
        x_rej = threshold_exact(pool_S[idx[keep]], np.ones(int(keep.sum())), [(0.0, l, w) for l, w in robbins], a_, d_)
        n_diff += (tau7["rule"][0] != x_rule) + (tau7["rejection"][0] != x_rej)
        g = int(np.searchsorted(pool_S, pool_S[int(np.searchsorted(FQc, 1 - a_ - 0.2))], side="left"))
        cut = pool_S[max(g - 1, 0)]
        n_low += (x_rule < cut) + (x_rej < cut)
    print(f"streams from the lower part of the range: the experiment's routine and the exact scan differ on {n_diff} of"
          f" {2 * n} thresholds ({n_low} of them lie below the first candidate of the earlier scan)")
    assert n_diff == 0 and n_low > 0
