"""Monte Carlo check of the bound for the cap on the bets (excess coverage at a given sample size) in the rare-subgroup design,
subgroup scores in the tail.  One betting component (weight 1) with constant coefficient c and bet lam.
Prints the smallest eta that satisfies the condition of the proposition at beta = 0.1, the simulated
median and 90% quantile of the excess over 400 paths, and the share of paths above the bound.
Usage: python code/check_cap_bound.py
"""
import numpy as np

rng = np.random.default_rng(20261203)
alpha, delta = 0.05, 0.05
pA, piA = 5e-4, 0.0105
vA, v0 = piA / pA, (1 - piA) / (1 - pA)
B = vA
rc = lambda c: c + B * max(1 - c, 0) - alpha


def types(c, p):
    """law of D^c(t) at the threshold with target tail p >= piA: (A, >=t), (A, <t), (off, >=t), (off, <t)."""
    probs = np.array([pA, 0.0, (1 - pA) * (p - piA) / (1 - piA), (1 - pA) * (1 - (p - piA) / (1 - piA))])
    D = np.array([alpha + c * (vA - 1) - vA, alpha + c * (vA - 1), alpha + c * (v0 - 1) - v0, alpha + c * (v0 - 1)])
    return probs, D


def eta_bound(c, lam, m, beta, L):
    M = alpha + (1 + abs(c)) * B
    kap = 1 + 4 / 3 * lam * rc(c)
    gam = 0.5 * kap * lam * M
    lb = np.log(1 / beta)
    for eta in np.linspace(1e-5, alpha - piA, 40000):
        pr, D = types(c, alpha - eta)
        W = pr @ D ** 2
        rhs = L / (m * lam) + kap * lam * W / 2 + (1 + gam) * np.sqrt(2 * W * lb / m) + 4 * (1 + gam) * M * lb / (3 * m)
        if eta >= rhs:
            return eta, W, kap, gam
    return None, None, kap, gam


def simulate(c, lam, m, R=400):
    etas = np.linspace(1e-5, alpha - piA, 4000)
    pg = alpha - etas
    lf = np.log1p(lam * types(c, alpha)[1])
    out = np.empty(R)
    for r in range(R):
        nA = rng.binomial(m, pA)
        n0 = m - nA
        u0 = np.sort(rng.random(n0))            # off A: in the tail at level p iff u <= (p - piA)/(1 - piA)
        n0ge = np.searchsorted(u0, (pg - piA) / (1 - piA), side="right")
        logW = nA * lf[0] + n0ge * lf[2] + (n0 - n0ge) * lf[3]
        ok = np.nonzero(logW >= np.log(1 / delta))[0]
        out[r] = etas[ok[0]] if len(ok) else alpha
    return out


if __name__ == "__main__":
    beta = 0.1
    for c, lam, m in [(1.0, 0.05, 20000), (1.0, 0.2, 5000), (alpha, 1 / (2 * rc(alpha)), 50000), (alpha, 0.01, 100000)]:
        eb, W, kap, gam = eta_bound(c, lam, m, beta, np.log(1 / delta))
        d = simulate(c, lam, m)
        print(f"c={c:.2f} lam={lam:.4f} m={m}: bound eta={None if eb is None else round(100*eb, 3)} pp "
              f"(kappa={kap:.3f}, gamma={gam:.2f}); simulated 90% quantile={100*np.quantile(d, 0.9):.3f} pp, "
              f"median={100*np.median(d):.3f} pp; share above bound={np.nan if eb is None else np.mean(d > eb):.3f} (allowed {beta})")
