"""Extended simulations for Section 6 (two-valued likelihood ratio).

A covariate region A has source mass pA and target mass piA, so v = vA = piA/pA on A and
v = v0 = (1-piA)/(1-pA) off A, and B = vA.  Off A the score is Unif(0,1).  On A it is
  kind 'high': above every off-A score (1 + Unif(0,1)), or
  kind 'low' : Unif(0,1)/2.
The least favourable family of the minimax theorem is kind 'high' with piA = 1 and pA = 1/B (v = B on A, 0 off A).
Each observation is stored as U = Q(S >= s), so 1{S >= t} = 1{U <= Q(S >= t)}; thresholds are
certified on a grid of target tails ALPHA - ETA, and the excess coverage of a threshold is its ETA.
The deployed threshold is therefore the exact threshold inf{t : W_m(t) >= 1/delta} rounded up to the grid.
The exact threshold undercovers if and only if W_m(q) >= 1/delta, where q is the target quantile; this
event is recorded for every rule and checkpoint in the arrays _raw_<rule> ("raw" failures).  A raw failure
is not always a failure of the rounded threshold, since the first grid point below q has ETA = -0.0005.
The last grid point has ETA = ALPHA: no score lies in its tail, so the wealth there is the wealth just above
all observed scores.  A recorded excess coverage of ALPHA therefore means that the exact threshold lies above
the last interior grid point (ETA = 0.04939); it is +infinity (the full set) only if the wealth at the last
grid point is still below 1/delta.  Configurations with record_inf = True store this event for every rule
and checkpoint in the arrays _inf_<rule>.  For Baseline II (hultberg) the event depends on a path only through
the number of subgroup points, so hultberg_inf recovers it from the stored counts _nA in every configuration.

Experiments (functions exp_*):  rare (rerun of the rare-subgroup design), varyB, sens (tuning constants),
delta (sample size needed at a fixed excess as delta decreases) and kl_table (the projection K(P,t)).
"""
import json, time, os
import numpy as np

ALPHA = 0.05
ETA = np.concatenate([[-0.002, -0.001, -0.0005], np.geomspace(1e-5, ALPHA, 700)])
PG = ALPHA - ETA
PGX = np.concatenate([PG, [ALPHA]])      # the grid, then the tail probability of q itself (raw failures)
CS_DENSE = np.array([-0.5, 0.0, 0.05, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
SS = np.searchsorted


def r_cap(c, B):
    c = np.asarray(c, float)
    return c + B * np.maximum(1.0 - c, 0.0) - ALPHA


def robbins_grid(lam0, lam_min, h0=0.2, iota=1.0):
    u, lams, ws = 0.0, [], []
    G = lambda x: 1.0 - np.log(np.e + x) ** (-iota)
    while lam0 * np.exp(-u) >= lam_min:
        un = u + h0 / np.log(np.e + u)
        lams.append(lam0 * np.exp(-u)); ws.append(G(un) - G(u)); u = un
    return np.array(lams), np.array(ws)


def dense_grid(B, cs=CS_DENSE, J=30, ratio=1.3, f0=0.95, s=1.4):
    j = np.arange(J); wj = (j + 1.0) ** (-s); wj /= wj.sum()
    cc, ll, ww = [], [], []
    for c in cs:
        cc += [c] * J; ll += list(f0 * ratio ** (-j) / r_cap(c, B)); ww += list(wj / len(cs))
    return np.array(cc), np.array(ll), np.array(ww)


def hzr_b(x, m0, delta):
    """Hultberg et al. (2026), Thm 4.8: b(x) = 1.44 sqrt(x h(x))."""
    h = 2 * np.log(np.log2(np.maximum(x, m0) / m0) + 1) + np.log(np.pi ** 2 / (6 * delta))
    return 1.44 * np.sqrt(x * h)


class Design:
    def __init__(self, pA, piA, kind):
        self.pA, self.piA, self.kind = float(pA), float(piA), kind
        self.vA = piA / pA; self.v0 = (1 - piA) / (1 - pA); self.B = self.vA

    def tails(self, p):
        """P(S >= t | A), P(S >= t | off A) at the threshold whose target tail is p."""
        if self.kind == "high":
            if p <= self.piA:
                return p / self.piA, 0.0
            return 1.0, (p - self.piA) / (1 - self.piA)
        t_off = p / (1 - self.piA)                 # 'low': needs the threshold above 1/2
        assert t_off <= 0.5
        return 0.0, t_off

    def constants(self):
        tA, t0 = self.tails(ALPHA)
        L = self.piA * self.vA * tA + (1 - self.piA) * self.v0 * t0
        K2 = self.pA * self.vA ** 2 + (1 - self.pA) * self.v0 ** 2
        cs = (L - ALPHA) / (K2 - 1)
        V = lambda c: (L - ALPHA ** 2) - 2 * c * (L - ALPHA) + c ** 2 * (K2 - 1)
        return dict(B=self.B, vA=self.vA, v0=self.v0, pA=self.pA, piA=self.piA, K2=K2, L=L, cstar=cs,
                    Vstar=V(cs), Valpha=V(ALPHA), V1=V(1.0))

    def type_probs(self, p):
        """source probabilities of the four types (A,>=), (A,<), (off,>=), (off,<) at target tail p."""
        tA, t0 = self.tails(p)
        return np.array([self.pA * tA, self.pA * (1 - tA), (1 - self.pA) * t0, (1 - self.pA) * (1 - t0)])

    def Dtypes(self, c):
        """D^c for the four types; c of shape (K,) -> (K, 4)."""
        c = np.atleast_1d(np.asarray(c, float))[:, None]
        return np.concatenate([ALPHA + c * (self.vA - 1) - self.vA, ALPHA + c * (self.vA - 1),
                               ALPHA + c * (self.v0 - 1) - self.v0, ALPHA + c * (self.v0 - 1)], axis=1)

    def draw(self, rng, n):
        isA = rng.random(n) < self.pA
        s = rng.random(n)
        U = np.empty(n); off = ~isA; pi = self.piA
        if self.kind == "high":
            U[off] = (1 - pi) * (1 - s[off]) + pi
            U[isA] = pi * (1 - s[isA])
        else:
            so = s[off]
            U[off] = (1 - pi) * (1 - so) + pi * np.clip(1 - 2 * so, 0, None)
            sa = 0.5 * s[isA]
            U[isA] = (1 - pi) * (1 - sa) + pi * (1 - 2 * sa)
        return isA, U


def logfactors(des, cs, lams):
    return np.log1p(np.asarray(lams, float)[:, None] * des.Dtypes(cs))


def merge(x, y):
    return np.sort(np.concatenate([x, y]), kind="stable") if len(y) else x


def plugin_c(ua, uo, des, clip):
    """clip of cov(v, v 1{S >= q_hat}) / var(v) over the points seen so far (sorted U on and off A);
    q_hat is their weighted (1-alpha)-quantile.  Same statistic as in sim_rare.py, in O(log n)."""
    nA, n0 = len(ua), len(uo); n = nA + n0
    if nA == 0 or n0 == 0:
        return ALPHA
    vA, v0 = des.vA, des.v0
    Wtot = vA * nA + v0 * n0; target = ALPHA * Wtot
    best = np.inf
    Wa = vA * (np.arange(nA) + 1) + v0 * SS(uo, ua, side="right")     # weight of {U <= ua[i]}
    i = int(SS(Wa, target, side="right"))
    if i < nA:
        best = ua[i]
    lo, hi = 0, n0                                                     # first j with weight of {U <= uo[j]} > target
    while lo < hi:
        mid = (lo + hi) // 2
        if v0 * (mid + 1) + vA * SS(ua, uo[mid], side="right") > target:
            hi = mid
        else:
            lo = mid + 1
    if lo < n0:
        best = min(best, uo[lo])
    kA, k0 = SS(ua, best, side="right"), SS(uo, best, side="right")
    vb = Wtot / n
    cov = (vA * vA * kA + v0 * v0 * k0) / n - vb * (vA * kA + v0 * k0) / n
    var = (vA * vA * nA + v0 * v0 * n0) / n - vb * vb
    return float(np.clip(cov / var, -clip, clip))


def lse(logw, LW):
    a = logw[:, None] + LW
    mx = a.max(axis=0)
    return mx + np.log(np.exp(a - mx).sum(axis=0))


def increment(lf, cnt):
    nAge, nA, n0ge, n0 = cnt
    return (lf[:, 0:1] * nAge[None, :] + lf[:, 1:2] * (nA - nAge)[None, :]
            + lf[:, 2:3] * n0ge[None, :] + lf[:, 3:4] * (n0 - n0ge)[None, :])


def checkpoints(M):
    return np.unique(np.round(np.geomspace(100, M, int(round(10 * np.log10(M / 100))) + 1)).astype(int))


_SETUP = {}


def setup(cfg):
    key = json.dumps(cfg, sort_keys=True)
    if key in _SETUP:
        return _SETUP[key]
    des = Design(cfg["pA"], cfg["piA"], cfg["kind"]); B = des.B
    S = dict(des=des, con=des.constants(), CHK=checkpoints(cfg["M"]))
    lam0 = 1 / (2 * (1 - ALPHA))
    S["pv"] = {}
    for name, clip, h0 in cfg["pvars"]:
        lp, wp = robbins_grid(lam0, 1e-5, h0=h0)
        S["pv"][name] = (clip, lp, np.log(wp))
    lp, wp = robbins_grid(lam0, 1e-5)
    S["lp"], S["lwp"] = lp, np.log(wp)
    cst = S["con"]["cstar"]
    S["fixed"] = {"oracle": cst, "fixed_alpha": ALPHA, "fixed_1": 1.0}
    S["lf_fx"] = {k: logfactors(des, np.full(len(lp), c), np.minimum(lp, 1 / (2 * r_cap(c, B))))
                  for k, c in S["fixed"].items() if k in cfg["rules"]}
    dc, dl, dw = dense_grid(B)
    S["lf_de"], S["lwd"] = logfactors(des, dc, dl), np.log(dw)
    S["lf_rs"] = np.log1p(lp[:, None] * np.array([[ALPHA - 1, ALPHA]]))
    _SETUP[key] = S
    return S


def one_path(args):
    """excess coverage of every rule at every checkpoint on one path."""
    cfg, rep = args
    S = setup(cfg); des = S["des"]; CHK = S["CHK"]; M = cfg["M"]; delta = cfg["delta"]; m0 = cfg["m0"]
    B, vA, v0 = des.B, des.vA, des.v0
    rules = cfg["rules"]; thr = np.log(1 / delta)
    rng = np.random.default_rng([cfg["seed"], rep])
    isA, U = des.draw(rng, M)
    keep = rng.random(M) < np.where(isA, vA, v0) / B
    nG = len(PGX)
    LWp = {n: np.zeros((len(v[1]), nG)) for n, v in S["pv"].items()}
    LWd = np.zeros((len(S["lwd"]), nG))
    LWf = {k: np.zeros((len(S["lp"]), nG)) for k in S["lf_fx"]}
    LWr = np.zeros((len(S["lp"]), nG))
    ua = np.empty(0); uo = np.empty(0)
    out = {}

    rec_inf = bool(cfg.get("record_inf"))

    def put(name, k, logW):
        ok = np.nonzero(logW[:-1] >= thr)[0]
        out.setdefault(name, np.empty(len(CHK)))[k] = ETA[ok[0]] if len(ok) else ALPHA
        out.setdefault("_raw_" + name, np.zeros(len(CHK), bool))[k] = logW[-1] >= thr      # W_m(q) >= 1/delta
        if rec_inf:                                 # exact threshold +infinity: no crossing even with an empty tail
            out.setdefault("_inf_" + name, np.zeros(len(CHK), bool))[k] = logW[-2] < thr

    a = 0; nA_seen = np.empty(len(CHK)); cpath = np.empty(len(CHK))
    for k, b in enumerate(CHK):
        Ub, Ab = U[a:b], isA[a:b]
        ua_b, uo_b = np.sort(Ub[Ab]), np.sort(Ub[~Ab])
        cnt = (SS(ua_b, PGX, side="right"), len(ua_b), SS(uo_b, PGX, side="right"), len(uo_b))
        lpl = {}
        for n, (clip, lp, lwp) in S["pv"].items():
            c_i = plugin_c(ua, uo, des, clip) if a > 0 else ALPHA          # from the earlier batches only
            lam_i = np.minimum(lp, 1 / (2 * r_cap(c_i, B)))
            LWp[n] += increment(logfactors(des, np.full(len(lp), c_i), lam_i), cnt)
            lpl[n] = lse(lwp, LWp[n])
            if n == "base":
                cpath[k] = c_i
        LWd += increment(S["lf_de"], cnt)
        ld = lse(S["lwd"], LWd)
        for name, pn, w in cfg["mixes"]:
            put(name, k, np.logaddexp(lpl[pn] + np.log(w), ld + np.log(1 - w)))
        if "plugin" in rules: put("plugin", k, lpl["base"])
        if "dense" in rules: put("dense", k, ld)
        for kf in LWf:
            LWf[kf] += increment(S["lf_fx"][kf], cnt)
            put(kf, k, lse(S["lwp"], LWf[kf]))
        ua, uo = merge(ua, ua_b), merge(uo, uo_b)
        if "rejection" in rules:
            ur = np.sort(Ub[keep[a:b]]); nge = SS(ur, PGX, side="right")
            LWr += S["lf_rs"][:, 0:1] * nge[None, :] + S["lf_rs"][:, 1:2] * (len(ur) - nge)[None, :]
            put("rejection", k, lse(S["lwp"], LWr))
        if "hultberg" in rules:
            NA, N0 = len(ua), len(uo)
            below = vA * (NA - SS(ua, PGX, side="right")) + v0 * (N0 - SS(uo, PGX, side="right"))
            Wn = vA ** 2 * NA + v0 ** 2 * N0
            cert = below >= (1 - ALPHA) * b + hzr_b(max(Wn, m0), m0, delta)
            ok = np.nonzero(cert[:-1])[0]
            out.setdefault("hultberg", np.empty(len(CHK)))[k] = ETA[ok[0]] if len(ok) else ALPHA
            out.setdefault("_raw_hultberg", np.zeros(len(CHK), bool))[k] = cert[-1]
            if rec_inf:
                out.setdefault("_inf_hultberg", np.zeros(len(CHK), bool))[k] = not cert[-2]
        nA_seen[k] = len(ua)
        a = b
    out["_nA"] = nA_seen; out["_c"] = cpath
    return out


def hultberg_inf(nA, checkpoints, cfg, design):
    """Baseline II: True where its threshold is +infinity, from the stored counts of subgroup points (_nA).

    With an empty tail every observation lies below the threshold, so the criterion of one_path at the last
    grid point depends on the path only through the number of subgroup points.  Equals _inf_hultberg where
    that array is stored (record_inf = True), and recovers it for the other configurations."""
    m = np.asarray(checkpoints, float)[None, :]
    nA = np.asarray(nA, float); n0 = m - nA
    below = design["vA"] * nA + design["v0"] * n0
    Wn = design["vA"] ** 2 * nA + design["v0"] ** 2 * n0
    return below < (1 - ALPHA) * m + hzr_b(np.maximum(Wn, cfg["m0"]), cfg["m0"], cfg["delta"])


def run(cfg, R, pool=None):
    t0 = time.time()
    jobs = [(cfg, rep) for rep in range(R)]
    res = pool.map(one_path, jobs, chunksize=max(1, R // 64)) if pool else [one_path(j) for j in jobs]
    out = {k: np.stack([r[k] for r in res]) for k in res[0]}
    S = setup(cfg)
    meta = dict(cfg=cfg, R=R, design=S["con"], checkpoints=S["CHK"].tolist(), seconds=round(time.time() - t0, 1))
    return out, meta


BASE = dict(delta=0.05, m0=1000.0, M=100_000, pvars=[["base", 3.0, 0.2]], mixes=[["rule", "base", 0.5]])
ALL_RULES = ["plugin", "dense", "oracle", "fixed_alpha", "fixed_1", "rejection", "hultberg"]


def cfg_rare(kind, seed):
    return dict(BASE, pA=5e-4, piA=0.0105, kind=kind, seed=seed, rules=ALL_RULES, record_inf=True)


def cfg_varyB(family, B, seed):
    if family == "lf":
        d = dict(pA=1.0 / B, piA=1.0, kind="high")
    else:
        d = dict(pA=0.0105 / B, piA=0.0105, kind=family)
    return dict(BASE, seed=seed, rules=["oracle", "rejection", "hultberg"], **d)


def cfg_sens(kind, seed):
    pv = [["base", 3.0, 0.2], ["C1.5", 1.5, 0.2], ["C6", 6.0, 0.2], ["h0.1", 3.0, 0.1], ["h0.4", 3.0, 0.4]]
    mx = [["rule", "base", 0.5], ["rule_C1.5", "C1.5", 0.5], ["rule_C6", "C6", 0.5], ["rule_h0.1", "h0.1", 0.5],
          ["rule_h0.4", "h0.4", 0.5], ["rule_w0.25", "base", 0.25], ["rule_w0.75", "base", 0.75]]
    return dict(BASE, pA=5e-4, piA=0.0105, kind=kind, seed=seed, rules=["oracle"], pvars=pv, mixes=mx)


# ---------------------------------------------------------------- the projection K(P, t)

def growth(des, p, c, lam):
    """E_P log(1 + lam D^c(t)) at the threshold with target tail p; c, lam arrays of one shape."""
    pr = des.type_probs(p)
    c = np.asarray(c, float); lam = np.asarray(lam, float)
    D = des.Dtypes(c.ravel()).reshape(c.shape + (4,))
    g = np.zeros(c.shape)
    for j in range(4):
        if pr[j] > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                g = g + pr[j] * np.log1p(lam * D[..., j])
    return g


def kl_projection(des, p, crange=(-3.0, 5.0), n=1201, zooms=6):
    """K(P,t) = sup over c and 0 <= lam <= 1/r(c) of the growth rate (range [0,B] of weights): zooming grid search."""
    c_lo, c_hi = crange; f_lo, f_hi = 0.0, 1.0
    for _ in range(zooms):
        cg = np.linspace(c_lo, c_hi, n)[:, None]; fg = np.linspace(f_lo, f_hi, n)[None, :]
        C = np.broadcast_to(cg, (n, n)); F = np.broadcast_to(fg, (n, n))
        G = growth(des, p, C, F / r_cap(C, des.B)); G = np.where(np.isfinite(G), G, -np.inf)
        i, j = np.unravel_index(np.argmax(G), G.shape)
        best = (float(G[i, j]), float(cg[i, 0]), float(fg[0, j] / r_cap(cg[i, 0], des.B)), float(fg[0, j]))
        dc, df = (c_hi - c_lo) / (n - 1), (f_hi - f_lo) / (n - 1)
        c_lo, c_hi = cg[i, 0] - 6 * dc, cg[i, 0] + 6 * dc
        f_lo, f_hi = max(0.0, fg[0, j] - 6 * df), min(1.0, fg[0, j] + 6 * df)
    return dict(K=best[0], c=best[1], lam=best[2], frac_of_cap=best[3])


def kl_benchmarks(des, eta):
    """rates (nats per observation) at the threshold with excess eta."""
    p = ALPHA - eta; con = des.constants(); B = des.B
    full = kl_projection(des, p)
    dc, dl, dw = dense_grid(B)
    g_dense = growth(des, p, dc, dl); kd = int(np.argmax(g_dense))
    cst = con["cstar"]; lam = np.linspace(0, 1 / (2 * r_cap(cst, B)), 20001)
    g_path = growth(des, p, np.full(lam.shape, cst), lam); kp = int(np.argmax(g_path))
    kl_bern = p * np.log(p / ALPHA) + (1 - p) * np.log((1 - p) / (1 - ALPHA))
    return dict(eta=eta, K=full["K"], K_c=full["c"], K_lam=full["lam"], K_frac_of_cap=full["frac_of_cap"],
                K_dense_grid=float(g_dense[kd]), dense_c=float(dc[kd]), dense_lam=float(dl[kd]),
                K_pathwise=float(g_path[kp]), path_lam=float(lam[kp]), path_cap=float(lam[-1]),
                quadratic=eta ** 2 / (2 * con["Vstar"]), K_rejection=float(kl_bern / B))


# ---------------------------------------------------------------- sample size needed as delta decreases

def cfg_delta(kind, seed, eta=0.01, M=1_000_000):
    return dict(pA=5e-4, piA=0.0105, kind=kind, seed=seed, eta=eta, M=M, m0=1000.0, clip=3.0,
                deltas=[10.0 ** (-k) for k in range(1, 11)])


def delta_setup(cfg):
    key = "D" + json.dumps(cfg, sort_keys=True)
    if key in _SETUP:
        return _SETUP[key]
    des = Design(cfg["pA"], cfg["piA"], cfg["kind"]); M = cfg["M"]
    CH = checkpoints(M)
    FINE = np.unique(np.concatenate([CH, np.round(np.geomspace(50, M, 261)).astype(int)]))
    lp, wp = robbins_grid(1 / (2 * (1 - ALPHA)), 1e-5)
    dc, dl, dw = dense_grid(des.B)
    S = dict(des=des, CH=CH, FINE=FINE, lp=lp, lwp=np.log(wp), lf_de=logfactors(des, dc, dl), lwd=np.log(dw),
             lf_rs=np.log1p(lp[:, None] * np.array([[ALPHA - 1, ALPHA]])))
    _SETUP[key] = S
    return S


def one_path_delta(args):
    """for each rule and delta: is the threshold with excess eta certified at each fine checkpoint?"""
    cfg, rep = args
    S = delta_setup(cfg); des = S["des"]; CH, FINE = S["CH"], S["FINE"]; M = cfg["M"]
    vA, v0, B = des.vA, des.v0, des.B
    p_t = ALPHA - cfg["eta"]
    rng = np.random.default_rng([cfg["seed"], rep])
    isA, U = des.draw(rng, M)
    keep = rng.random(M) < np.where(isA, vA, v0) / B
    ge = U <= p_t
    cA = np.cumsum(isA)[FINE - 1]; cAge = np.cumsum(isA & ge)[FINE - 1]
    cge = np.cumsum(ge)[FINE - 1]; c0 = FINE - cA; c0ge = cge - cAge
    cnt = np.stack([cAge, cA - cAge, c0ge, c0 - c0ge]).astype(float)            # (4, F) cumulative type counts
    ld = lse(S["lwd"], S["lf_de"] @ cnt)
    # plug-in component: coefficient constant on each coarse batch, computed from the earlier batches
    lp, lwp = S["lp"], S["lwp"]
    LW = np.zeros((len(lp), len(FINE))); base = np.zeros(len(lp)); cnt0 = np.zeros(4)
    ua = np.empty(0); uo = np.empty(0); a = 0
    for b in CH:
        c_i = plugin_c(ua, uo, des, cfg["clip"]) if a > 0 else ALPHA
        lf = logfactors(des, np.full(len(lp), c_i), np.minimum(lp, 1 / (2 * r_cap(c_i, B))))
        sel = (FINE > a) & (FINE <= b)
        LW[:, sel] = base[:, None] + lf @ (cnt[:, sel] - cnt0[:, None])
        j = int(SS(FINE, b)); base = LW[:, j].copy(); cnt0 = cnt[:, j].copy()
        Ub, Ab = U[a:b], isA[a:b]
        ua, uo = merge(ua, np.sort(Ub[Ab])), merge(uo, np.sort(Ub[~Ab]))
        a = b
    LW[:, FINE < CH[0]] = (logfactors(des, np.full(len(lp), ALPHA), np.minimum(lp, 1 / (2 * r_cap(ALPHA, B))))
                           @ cnt[:, FINE < CH[0]])
    lrule = np.logaddexp(lse(lwp, LW), ld) + np.log(0.5)
    kge = np.cumsum(keep & ge)[FINE - 1].astype(float); kn = np.cumsum(keep)[FINE - 1].astype(float)
    lrs = lse(lwp, S["lf_rs"][:, 0:1] * kge[None, :] + S["lf_rs"][:, 1:2] * (kn - kge)[None, :])
    below = vA * (cA - cAge) + v0 * (c0 - c0ge); Wn = vA ** 2 * cA + v0 ** 2 * c0
    out = {}
    for name in ("rule", "rejection", "hultberg"):
        out[name] = np.zeros((len(cfg["deltas"]), len(FINE)), bool)
    for i, d in enumerate(cfg["deltas"]):
        out["rule"][i] = lrule >= np.log(1 / d)
        out["rejection"][i] = lrs >= np.log(1 / d)
        out["hultberg"][i] = below >= (1 - ALPHA) * FINE + hzr_b(np.maximum(Wn, cfg["m0"]), cfg["m0"], d)
    return out


def run_delta(cfg, R, pool=None):
    t0 = time.time()
    jobs = [(cfg, rep) for rep in range(R)]
    res = pool.map(one_path_delta, jobs, chunksize=max(1, R // 64)) if pool else [one_path_delta(j) for j in jobs]
    S = delta_setup(cfg)
    frac = {k: np.mean([r[k] for r in res], axis=0) for k in res[0]}             # P(certified at m), (deltas, F)
    first = {k: np.array([[(S["FINE"][np.argmax(r[k][i])] if r[k][i].any() else np.inf)
                           for i in range(len(cfg["deltas"]))] for r in res]) for k in res[0]}
    meta = dict(cfg=cfg, R=R, design=S["des"].constants(), fine=S["FINE"].tolist(), seconds=round(time.time() - t0, 1),
                bench=kl_benchmarks(S["des"], cfg["eta"]))
    return frac, first, meta
