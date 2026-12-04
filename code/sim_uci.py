"""Experiment 5 (the UCI table): recalibration on four UCI datasets under exponential-tilt shift.

Design of Pournaderi (2026a, Sec. 6.3): a random forest (200 trees, min_samples_leaf = 5) is fitted on a
training split; the remaining pool is the source population P (its empirical law) and the target Q is its
exponential tilt, v(x) = exp(x'beta) / mean_pool exp(x'beta).  Score S = |y - yhat|, so the prediction set
{y : |y - yhat| <= tau} has length 2 tau in the units of y.  Calibration streams are i.i.d. draws from the pool,
thresholds are recomputed at 31 geometric checkpoints from 100 to 10^5, coverage under Q is exact on the pool.
Thresholds are computed exactly (scan_candidates, first_crossing): the candidates are -infinity and all the
distinct pool scores, and the wealth is taken at the right limit of each candidate.
Rules: 'rule' (Algorithm 1: half plug-in Robbins component, half dense full-cap mixture), 'oracle' (Robbins
component with c* computed on the pool), 'rejection' (thinning with probability v/B, then unweighted betting
with Robbins bets) and 'hultberg' (Hultberg et al. 2026, Thm 4.8, m0 = 1000).

The pool (scores and tilt scores) is either fitted from data/<dataset>.csv (--pool fit, needs scikit-learn;
this is what the paper does) or read from code/results/uci_pool_<dataset>.npz (--pool stored: the pool of the
paper's run, so that the streams do not depend on the scikit-learn version).  One random generator per
dataset draws the streams one after the other, so a run with fewer streams reproduces the first streams of
a longer run exactly.

Usage: python code/sim_uci.py <dataset> <streams> [--pool fit|stored] [--tilt original|B4] [--out DIR]
Writes uci_<dataset>.json (summaries), uci_<dataset>.npz (per-stream excess coverage and thresholds) and, with
--pool fit, uci_pool_<dataset>.npz into DIR (default: outputs/results).
"""
import argparse, os, sys, json, time
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import r_cap, robbins_grid, hzr_b

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = Path(HERE).parent / "data"
STORED = Path(HERE) / "results"
alpha, delta = 0.1, 0.05
M = 100_000
CHK = np.unique(np.round(np.geomspace(100, M, 31)).astype(int))
CS_DENSE = np.array([-0.5, 0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
CLIP = 3.0
SPEC = {"wine": (np.array([0.5, 1] + [0] * 9), 1500, 1), "abalone": (np.array([0, 0, 10, 10, 0, 0, 0, 0, 0]), 1000, 2),
        "concrete": (np.array([0.01, 0.01] + [0] * 6), 300, 3), "ccpp": (np.array([0.2, 0, 0, 0]), 2000, 4)}


def fitted_pool(name):
    """Scores |y - yhat| and tilt scores x'beta of the calibration pool; the forest is fitted on the training split."""
    from sklearn.ensemble import RandomForestRegressor
    A = np.loadtxt(DATA / f"{name}.csv", delimiter=",")
    X, Y = A[:, :-1], A[:, -1]
    beta, n_tr, seed = SPEC[name]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(Y))
    tr, rest = perm[:n_tr], perm[n_tr:]
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=1, random_state=0).fit(X[tr], Y[tr])
    S = np.abs(Y[rest] - rf.predict(X[rest]))
    z0 = X[rest] @ beta
    return S, z0


def stored_pool(name):
    """The pool of the paper's run (code/results/uci_pool_<name>.npz)."""
    z = np.load(STORED / f"uci_pool_{name}.npz")
    return z["score"], z["tilt_score"]


def setting(name, tilt, pool="fit"):
    S, z0 = fitted_pool(name) if pool == "fit" else stored_pool(name)
    S_pool, z_pool = S.copy(), z0.copy()

    def ratio(scale):
        z = scale * z0
        e = np.exp(z - z.max())
        v = e / e.mean()
        return v, float(v.max())
    if tilt == "original":
        v, B = ratio(1.0)
    else:
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if ratio(mid)[1] < 4.0 else (lo, mid)
        v, B = ratio(hi)
    o = np.argsort(S, kind="stable")
    S, v = S[o], v[o]
    n = len(S)
    FQc = np.cumsum(v / n)
    q = S[np.searchsorted(FQc, 1 - alpha - 1e-12)]
    K2 = float(np.mean(v ** 2))
    L = float(np.mean(v ** 2 * (S >= q)))
    QSq = float(np.mean(v * (S >= q)))
    cstar = (L - QSq) / (K2 - 1)
    Vf = lambda c: float(np.mean((alpha + c * (v - 1) - v * (S >= q)) ** 2) - np.mean(alpha + c * (v - 1) - v * (S >= q)) ** 2)
    gs, inv = np.unique(S, return_inverse=True)
    jump = np.bincount(inv, weights=v / n)                 # F_Q jump at each distinct score (tied points summed)
    info = dict(n_pool=n, n_distinct=int(len(gs)), B=B, vmin=float(v.min()), K2=K2, L=L, cstar=cstar, Vstar=Vf(cstar),
                Valpha=Vf(alpha), V1=Vf(1.0), q=float(q), max_atom_pp=float(100 * v.max() / n),
                max_jump_pp=float(100 * jump.max()), mean_jump_pp=float(100 * jump.mean()))
    return S, v, B, q, FQc, info, (S_pool, z_pool)


def r_V(c, alpha, B, vmin):
    """-min over u in [vmin, B], j in {0,1} of alpha + c(u-1) - u j."""
    c = np.asarray(c, float)
    return c - alpha + (1 - c) * np.where(c <= 1, B, vmin)


def scan_candidates(S, FQc):
    """Candidate thresholds for the exact inversion of the wealth on a sorted pool S.

    The wealth W(t) uses 1{S >= t}: it is a left-continuous step function of t that is constant below the
    smallest pool score, between consecutive distinct pool scores and beyond the largest one.  Hence
    inf{t : W(t) >= 1/delta} is the smallest candidate c among -inf and the distinct pool scores whose RIGHT
    limit W(c+), computed with 1{S > c}, reaches 1/delta.  The candidates cover the whole range of the scores:
    a scan that starts at a higher score returns that score whenever the wealth has crossed below it, which is
    still valid but is not the infimum.  The last candidate is the largest pool score: a crossing there
    certifies the finite threshold max(S).
    Returns the candidates, the number of pool points with S <= candidate, and F_Q at each candidate.
    """
    cand = np.concatenate([[-np.inf], np.unique(S)])
    split = np.searchsorted(S, cand, side="right")
    FQ_at = np.concatenate([[0.0], FQc])[split]
    return cand, split, FQ_at


def wealth_increment(Bm, Am, cnt, split):
    """log-wealth increment at the right limit of every candidate c, for every component (rows of Bm, Am):
    sum over pool points with S <= c of cnt * Bm, plus sum over pool points with S > c of cnt * Am."""
    cB = np.concatenate([np.zeros((Bm.shape[0], 1)), np.cumsum(Bm * cnt[None, :], axis=1)], axis=1)
    totA = Am @ cnt
    cA = np.concatenate([np.zeros((Am.shape[0], 1)), np.cumsum(Am * cnt[None, :], axis=1)], axis=1)
    return cB[:, split] + totA[:, None] - cA[:, split]


def first_crossing(lw, thr, cand, FQ_at):
    """(excess coverage, threshold) of the first candidate whose right-limit log-wealth reaches thr."""
    ok = np.nonzero(lw >= thr)[0]
    return (FQ_at[ok[0]] - (1 - alpha), cand[ok[0]]) if len(ok) else (alpha, np.inf)


def plugin_coefficient(C, v, S, clip=CLIP):
    """Clipped empirical regression coefficient of v 1{S >= q_hat} on v, from the counts C of the pool points
    drawn so far.  q_hat is the weighted empirical (1 - alpha)-quantile, and every pool point whose score
    equals q_hat counts as S >= q_hat (tied scores are not split)."""
    a = C.sum()
    wv = C * v
    cw = np.cumsum(wv[::-1])                                   # weighted mass from the top score down
    kk = int(np.searchsorted(cw, alpha * wv.sum(), side="right")) + 1
    top = (S >= S[len(S) - kk]).astype(float)                  # {S >= q_hat}
    mv, mv2 = (C @ v) / a, (C @ v ** 2) / a
    y1, y2 = (C @ (v * top)) / a, (C @ (v ** 2 * top)) / a
    var = mv2 - mv * mv
    return float(np.clip((y2 - mv * y1) / var, -clip, clip)) if var > 1e-12 else alpha


def interval_length(tau):
    """Length of the interval {y : |y - yhat| <= tau}: 2 tau, +inf for the full set (tau = +inf) and 0 for the
    empty set (tau = -inf)."""
    return 2 * np.maximum(np.asarray(tau, float), 0.0)


RULES = ["rule", "oracle", "rejection", "hultberg"]


def stream_runner(S, v, B, FQc, cstar, vmin):
    """Sets up the four rules on the sorted pool (S, v) and returns the function that runs them on one stream.

    one_stream(idx, keep, checkpoints) takes the pool indices of the draws, the acceptance flags of rejection
    sampling and the checkpoints; it returns two dicts (excess coverage, threshold) with one array over the
    checkpoints per rule.  The experiment (run) and the checks in check_ties.py both go through this function.
    """
    n = len(S)
    cand, split, FQ_at = scan_candidates(S, FQc)                                   # -inf and every distinct pool score
    gall = np.unique(S)                                                            # all distinct pool scores
    gend = np.searchsorted(S, gall, side="right") - 1                              # last pool index of each tie group
    # components
    lp, wp = robbins_grid(1 / (2 * (1 - alpha)), 1e-5)
    lo_ = np.minimum(lp, 1 / (2 * r_cap(cstar, alpha, B)))
    dc_c = np.repeat(CS_DENSE, 30)
    jj = np.tile(np.arange(30), len(CS_DENSE))
    dc_l = 0.95 * 1.3 ** (-jj) / r_V(dc_c, alpha, B, vmin)
    dc_w = ((jj + 1.0) ** -1.4) / np.sum((np.arange(30) + 1.0) ** -1.4) / len(CS_DENSE)
    lr = lp.copy()

    def logf(cs, lams, vv):
        base = alpha + cs[:, None] * (vv[None, :] - 1)
        return np.log1p(lams[:, None] * base), np.log1p(lams[:, None] * (base - vv[None, :]))   # (<t), (>=t)
    Bd, Ad = logf(dc_c, dc_l, v)
    Bo, Ao = logf(np.full(len(lo_), cstar), lo_, v)
    Br_, Ar_ = np.log1p(lr * alpha), np.log1p(lr * (alpha - 1))

    def inc(Bm, Am, cnt):
        return wealth_increment(Bm, Am, cnt, split)

    def lse(logw, LW):
        a = logw[:, None] + LW
        mx = a.max(0)
        return mx + np.log(np.exp(a - mx).sum(0))

    thr = np.log(1 / delta)

    def first(lw):
        return first_crossing(lw, thr, cand, FQ_at)

    def one_stream(idx, keep, checkpoints=CHK):
        DEL = {k: np.full(len(checkpoints), np.nan) for k in RULES}
        TAU = {k: np.full(len(checkpoints), np.nan) for k in RULES}
        LWp = np.zeros((len(lp), len(cand)))
        LWd = np.zeros((len(dc_l), len(cand)))
        LWo = np.zeros((len(lo_), len(cand)))
        LWr = np.zeros((len(lr), len(cand)))
        C = np.zeros(n)
        a = 0
        for k, b in enumerate(checkpoints):
            # plug-in coefficient from the earlier batches
            ci = alpha if a == 0 else plugin_coefficient(C, v, S)
            cnt = np.bincount(idx[a:b], minlength=n).astype(float)
            lam_i = np.minimum(lp, 1 / (2 * r_cap(ci, alpha, B)))
            Bp, Ap = logf(np.full(len(lp), ci), lam_i, v)
            LWp += inc(Bp, Ap, cnt)
            LWd += inc(Bd, Ad, cnt)
            LWo += inc(Bo, Ao, cnt)
            ck = np.bincount(idx[a:b][keep[a:b]], minlength=n).astype(float)
            LWr += inc(np.repeat(Br_[:, None], n, 1), np.repeat(Ar_[:, None], n, 1), ck)
            C += cnt
            a = b
            lpl, ldl = lse(np.log(wp), LWp), lse(np.log(dc_w), LWd)
            DEL["rule"][k], TAU["rule"][k] = first(np.logaddexp(lpl, ldl) + np.log(0.5))
            DEL["oracle"][k], TAU["oracle"][k] = first(lse(np.log(wp), LWo))
            DEL["rejection"][k], TAU["rejection"][k] = first(lse(np.log(wp), LWr))
            # Hultberg et al.: smallest pool score t with sum v 1{S <= t} >= (1-alpha) m + b(max(W, m0))
            cwv = np.cumsum(C * v)[gend]                    # tied pool scores are counted together
            Wm = float(C @ v ** 2)
            lvl = (1 - alpha) * b + hzr_b(max(Wm, 1000.0), 1000.0, delta)
            i = int(np.searchsorted(cwv, lvl - 1e-9))
            if i < len(gall):
                DEL["hultberg"][k], TAU["hultberg"][k] = FQc[gend[i]] - (1 - alpha), gall[i]
            else:
                DEL["hultberg"][k], TAU["hultberg"][k] = alpha, np.inf
        return DEL, TAU
    return one_stream


def run(name, R, tilt="original", pool="fit"):
    """Returns (summaries, per-stream arrays, pool)."""
    S, v, B, q, FQc, info, pool_arrays = setting(name, tilt, pool)
    n = len(S)
    one_stream = stream_runner(S, v, B, FQc, info["cstar"], info["vmin"])
    DEL = {k: np.full((R, len(CHK)), np.nan) for k in RULES}
    TAU = {k: np.full((R, len(CHK)), np.nan) for k in RULES}
    rng = np.random.default_rng(100 + list(SPEC).index(name) + (0 if tilt == "original" else 10))
    t0 = time.time()
    for rep in range(R):
        idx = rng.integers(0, n, size=M)
        keep = rng.random(M) < v[idx] / B
        d_rep, t_rep = one_stream(idx, keep)
        for kname in RULES:
            DEL[kname][rep], TAU[kname][rep] = d_rep[kname], t_rep[kname]
        if rep % 10 == 0:
            print(f"{name} {tilt} rep {rep} {time.time()-t0:.0f}s", flush=True)
    res = dict(info=info, checkpoints=CHK.tolist(), alpha=alpha, delta=delta, streams=R)
    for kname in RULES:
        X = DEL[kname]
        Tt = TAU[kname]
        res[kname] = dict(median=np.median(X, 0).tolist(), q90=np.quantile(X, 0.9, axis=0).tolist(),
                          full=(Tt == np.inf).mean(0).tolist(), fail=float((X < -1e-12).any(axis=1).mean()),
                          median_len=np.median(interval_length(Tt), 0).tolist())
    paths = {**{"excess_" + k: DEL[k] for k in RULES}, **{"tau_" + k: TAU[k] for k in RULES}}
    return res, paths, pool_arrays


def run_and_save(name, R, tilt="original", pool="fit", out=None):
    out = Path(out) if out else Path(HERE).parent / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    res, paths, (S_pool, z_pool) = run(name, R, tilt, pool)
    stem = f"uci_{name}" if tilt == "original" else f"uci_{name}_{tilt}"
    with open(out / f"{stem}.json", "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(out / f"{stem}.npz", **paths)
    if pool == "fit":
        np.savez_compressed(out / f"uci_pool_{name}.npz", score=S_pool, tilt_score=z_pool)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=list(SPEC))
    ap.add_argument("streams", type=int)
    ap.add_argument("--pool", choices=["fit", "stored"], default="fit")
    ap.add_argument("--tilt", choices=["original", "B4"], default="original")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    name = a.dataset
    res = run_and_save(name, a.streams, a.tilt, a.pool, a.out)
    print(json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in res["info"].items()}))
    ck = res["checkpoints"]
    for kname in ["rule", "oracle", "rejection", "hultberg"]:
        r = res[kname]
        sel = [ck.index(c) for c in ck if c in (1000, 10000, 100000)] if 1000 in ck else [8, 20, 30]
        print(kname, "fail", r["fail"], "median pp", [round(100 * r["median"][i], 3) for i in sel],
              "len", [round(r["median_len"][i], 3) for i in sel], "full", [r["full"][i] for i in sel])
