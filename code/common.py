"""Shared pieces: the Robbins-type bet grid, coefficient grids, and the cap r(c).

Robbins-type grid (the lemma 'A Robbins-type grid' of the paper): u_0 = 0, u_{j+1} = u_j + h0 / log(e + u_j),
lambda_j = lambda0 * exp(-u_j), w_j = G(u_{j+1}) - G(u_j), G(u) = 1 - log(e + u)^(-iota).
Only components with lambda_j >= lam_min are evaluated; the evaluated wealth is at most the
full wealth on every path, so validity is kept (see the implementation note of the algorithm in the paper).
"""
import numpy as np


def r_cap(c, alpha, B):
    """-min D^c over v in [0, B]: r(c) = c + B (1 - c)_+ - alpha."""
    c = np.asarray(c, float)
    return c + B * np.maximum(1.0 - c, 0.0) - alpha


def robbins_grid(lam0, lam_min, h0=0.2, iota=1.0):
    u, lams, ws = 0.0, [], []
    G = lambda x: 1.0 - np.log(np.e + x) ** (-iota)
    while lam0 * np.exp(-u) >= lam_min:
        un = u + h0 / np.log(np.e + u)
        lams.append(lam0 * np.exp(-u))
        ws.append(G(un) - G(u))
        u = un
    return np.array(lams), np.array(ws)


def dense_grid(alpha, B, cs, J=30, ratio=1.3, f0=0.95, s=1.4):
    """dense full-cap mixture: for each c, bets f0 * ratio^-j / r(c), weights prop. to (j+1)^-s, c uniform."""
    comps_c, comps_l, comps_w = [], [], []
    j = np.arange(J)
    wj = (j + 1.0) ** (-s)
    wj /= wj.sum()
    for c in cs:
        lam = f0 * ratio ** (-j) / r_cap(c, alpha, B)
        comps_c += [c] * J
        comps_l += list(lam)
        comps_w += list(wj / len(cs))
    return np.array(comps_c), np.array(comps_l), np.array(comps_w)


def hzr_b(x, m0, delta):
    """Hultberg et al. (2026), Thm 4.8, miscoverage loss: b(x) = 1.44 sqrt(x h(x))."""
    h = 2 * np.log(np.log2(np.maximum(x, m0) / m0) + 1) + np.log(np.pi ** 2 / (6 * delta))
    return 1.44 * np.sqrt(x * h)
