"""The numbers quoted in the text of Section 6 and in the simulation details, from the outputs of run_ext.py and sim_uci.py.

Writes <out>/summaries/{rare,varyB,delta,sens,uci}.json and prints a short report.  Excess coverage is in
percentage points (pp).  Standard errors of medians and of ratios of medians are bootstrap standard errors
(1,000 resamples of the paths, drawn with numpy.random.default_rng(2026) in the order of the report); they
are Monte Carlo quantities and change in the second significant digit with the resampling seed.

Usage: python code/summaries.py [--results DIR] [--out DIR]
       default results: code/results (the outputs behind the paper); default out: outputs
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_ext  # noqa: E402

ALPHA, DELTA, PI_A, P_A = 0.05, 0.05, 0.0105, 5e-4
RULES = ["rule", "plugin", "dense", "oracle", "fixed_alpha", "fixed_1", "rejection", "hultberg"]
rng = np.random.default_rng(2026)


def boot_med(x, nb=1000):
    n = len(x); idx = rng.integers(0, n, (nb, n))
    return float(np.std(np.median(x[idx], axis=1)))


def boot_ratio(x, y, nb=1000):
    n = len(x); idx = rng.integers(0, n, (nb, n))
    return float(np.std(np.median(x[idx], axis=1) / np.median(y[idx], axis=1)))


def grey(Vstar, m):
    """The reference curve of the rare-subgroup and largest-weight figures (pp)."""
    return 100 * np.sqrt(2 * Vstar * (np.log(1 / DELTA) + np.log(np.log(m))) / m)


def fl(x):
    return [float(v) for v in np.asarray(x).ravel()]


def main(res, out):
    def load(name):
        return dict(np.load(res / f"{name}.npz")), json.load(open(res / f"{name}_meta.json"))
    out.mkdir(parents=True, exist_ok=True)
    rep = []

    # ------------------------------------------------------------ rare subgroup (Experiments 1-2)
    S = {}; ratios = {}
    for kind in ("high", "low"):
        Z, meta = load(f"rare_{kind}"); ck = np.array(meta["checkpoints"]); d = meta["design"]
        i3, i4, i5 = (int(np.where(ck == x)[0][0]) for x in (1000, 10000, 100000))
        S[kind] = {}
        for k in RULES:
            X = Z[k]; med = np.median(X, 0)
            S[kind][k] = dict(med=fl(100 * med[[i3, i4, i5]]), q90=fl(100 * np.quantile(X, 0.9, axis=0)[[i3, i4, i5]]),
                              se=[boot_med(100 * X[:, i]) for i in (i3, i4, i5)],
                              full3=float(Z["_inf_" + k][:, i3].mean()),          # exact threshold +infinity at m = 10^3
                              ceil3=float((X[:, i3] >= ALPHA - 1e-12).mean()),   # threshold above the last interior grid point
                              fail=float((X < 0).any(axis=1).mean()),
                              fail_raw=float(Z["_raw_" + k].any(axis=1).mean()),
                              first_notfull=int(ck[np.argmax(med < ALPHA - 1e-12)]),
                              p_ge_pi_1e3=float((X[:, i3] >= PI_A - 1e-12).mean()))
        M = {k: np.median(Z[k], 0) for k in RULES}
        late = ck >= 10000; mid = (ck >= 1000) & (ck <= 10000)
        r = dict(oracle_over_grey_1e5=float(100 * M["oracle"][i5] / grey(d["Vstar"], 1e5)),
                 rule_over_oracle_1e5=float(M["rule"][i5] / M["oracle"][i5]),
                 rule_over_oracle_1e5_se=boot_ratio(Z["rule"][:, i5], Z["oracle"][:, i5]),
                 rule_over_oracle_max_m_ge_1e4=float((M["rule"] / M["oracle"])[late].max()),
                 rule_over_oracle_range_1e3_1e4=fl([(M["rule"] / M["oracle"])[mid].min(), (M["rule"] / M["oracle"])[mid].max()]),
                 plugin_over_oracle_1e5=float(M["plugin"][i5] / M["oracle"][i5]),
                 plugin_over_oracle_1e5_se=boot_ratio(Z["plugin"][:, i5], Z["oracle"][:, i5]),
                 fixed_alpha_over_oracle_1e5=float(M["fixed_alpha"][i5] / M["oracle"][i5]),
                 fixed_alpha_over_oracle_1e5_se=boot_ratio(Z["fixed_alpha"][:, i5], Z["oracle"][:, i5]),
                 fixed_1_over_oracle_1e5=float(M["fixed_1"][i5] / M["oracle"][i5]),
                 fixed_1_over_oracle_1e5_se=boot_ratio(Z["fixed_1"][:, i5], Z["oracle"][:, i5]),
                 rejection_over_rule_1e5=float(M["rejection"][i5] / M["rule"][i5]),
                 hultberg_over_rule_1e5=float(M["hultberg"][i5] / M["rule"][i5]),
                 rejection_over_rule_range_1e4_1e5=fl([(M["rejection"] / M["rule"])[late].min(), (M["rejection"] / M["rule"])[late].max()]),
                 hultberg_over_rule_range_1e4_1e5=fl([(M["hultberg"] / M["rule"])[late].min(), (M["hultberg"] / M["rule"])[late].max()]))
        ratios[kind] = r
        rep.append(f"rare, {kind}: medians (pp) at 1e3, 1e4, 1e5")
        for k in RULES:
            rep.append(f"   {k:12s} " + "  ".join(f"{v:.3f}" for v in S[kind][k]["med"]) + f"   full at 1e3 {S[kind][k]['full3']:.3f} (grid ceiling {S[kind][k]['ceil3']:.3f})")
        rep.append(f"   ratios of medians at 1e5: rule/oracle {r['rule_over_oracle_1e5']:.3f} (se {r['rule_over_oracle_1e5_se']:.3f}), "
                   f"plug-in/oracle {r['plugin_over_oracle_1e5']:.3f} ({r['plugin_over_oracle_1e5_se']:.3f}), "
                   f"fixed alpha/oracle {r['fixed_alpha_over_oracle_1e5']:.3f} ({r['fixed_alpha_over_oracle_1e5_se']:.3f}), "
                   f"fixed 1/oracle {r['fixed_1_over_oracle_1e5']:.3f} ({r['fixed_1_over_oracle_1e5_se']:.3f})")
        rep.append(f"   rejection/rule {r['rejection_over_rule_1e5']:.2f}, Hultberg/rule {r['hultberg_over_rule_1e5']:.2f} at 1e5; "
                   f"rejection/rule for m in [1e4, 1e5]: {r['rejection_over_rule_range_1e4_1e5'][0]:.2f} to {r['rejection_over_rule_range_1e4_1e5'][1]:.2f}; "
                   f"rule/oracle: max for m >= 1e4 {r['rule_over_oracle_max_m_ge_1e4']:.3f}, range for m in [1e3, 1e4] "
                   f"{r['rule_over_oracle_range_1e3_1e4'][0]:.3f} to {r['rule_over_oracle_range_1e3_1e4'][1]:.3f}; "
                   f"oracle median / reference curve at 1e5 {r['oracle_over_grey_1e5']:.3f}")
    des_low = sim_ext.Design(P_A, PI_A, "low"); cst_low = des_low.constants()["cstar"]; B = des_low.B
    extra = dict(max_se=[max(S[k][r_]["se"][j] for k in S for r_ in RULES) for j in range(3)],
                 max_fail=max(S[k][r_]["fail"] for k in S for r_ in RULES),
                 max_fail_raw=max(S[k][r_]["fail_raw"] for k in S for r_ in RULES),
                 p_ge_pi_1e3_low_min=min(S["low"][r_]["p_ge_pi_1e3"] for r_ in RULES),
                 unseen_bound=float((1 - P_A) ** 1000 - DELTA),
                 cap_plugin_start=float(1 / (2 * sim_ext.r_cap(ALPHA, B))), cap_dense_c1=float(0.95 / sim_ext.r_cap(1.0, B)),
                 cap_oracle_low=float(1 / (2 * sim_ext.r_cap(cst_low, B))))
    rep.append(f"rare: largest bootstrap SE of a median (pp) at 1e3, 1e4, 1e5: {[round(v, 3) for v in extra['max_se']]}; "
               f"largest failure rate {extra['max_fail_raw']:.3f} (exact threshold), {extra['max_fail']:.3f} (threshold rounded up to the grid); "
               f"P(excess >= pi_A) at 1e3, low design: Algorithm 1 "
               f"{S['low']['rule']['p_ge_pi_1e3']:.3f}, min over rules {extra['p_ge_pi_1e3_low_min']:.3f}, bound of the theorem on unseen regions {extra['unseen_bound']:.3f}")
    for kind in ("high", "low"):
        rep.append(f"   rare, {kind}: paths of 1000 with a failure, exact threshold / rounded to the grid: "
                   + ", ".join(f"{k} {round(1000 * S[kind][k]['fail_raw'])}/{round(1000 * S[kind][k]['fail'])}" for k in RULES))
    rep.append(f"   caps: 1/(2 r(alpha)) = {extra['cap_plugin_start']:.4f}, 0.95/r(1) = {extra['cap_dense_c1']:.3f}, "
               f"1/(2 r(c*)) in the low design = {extra['cap_oracle_low']:.4f}")
    json.dump(dict(S, ratios=ratios, extra=extra), open(out / "rare.json", "w"), indent=1)

    # ------------------------------------------------------------ vary B (Experiment 3)
    VB = {}; BS = (5, 10, 21, 50, 100)
    for fam in ("lf", "high", "low"):
        for Bv in BS:
            Z, meta = load(f"varyB_{fam}_{Bv}"); d = meta["design"]; ck = np.array(meta["checkpoints"])
            i4 = int(np.where(ck == 10000)[0][0])
            rules = {}
            for k in ("rule", "oracle", "rejection", "hultberg"):
                X = Z[k]
                rules[k] = dict(med5=float(100 * np.median(X[:, -1])), q90=float(100 * np.quantile(X[:, -1], 0.9)),
                                med4=float(100 * np.median(X[:, i4])), full5=float((X[:, -1] >= ALPHA - 1e-12).mean()),
                                fail=float((X < 0).any(axis=1).mean()), fail_raw=float(Z["_raw_" + k].any(axis=1).mean()))
            rules["hultberg"]["inf5"] = float(sim_ext.hultberg_inf(Z["_nA"], ck, meta["cfg"], d)[:, -1].mean())
            VB[f"{fam}_{Bv}"] = dict(design=d, grey=float(grey(d["Vstar"], 1e5)),
                                     Rm=float(100 * min(ALPHA, np.sqrt(ALPHA * Bv * np.log(1 / DELTA) / 1e5))),
                                     rules=rules, nA_med=float(np.median(Z["_nA"][:, -1])))
        g = lambda k: np.array([VB[f"{fam}_{b}"]["rules"][k]["med5"] for b in BS])
        rep.append(f"vary B, family {fam}: medians (pp) at 1e5 for B = 5, 10, 21, 50, 100")
        for k in ("rule", "oracle", "rejection", "hultberg"):
            rep.append(f"   {k:10s} " + "  ".join(f"{v:.3f}" for v in g(k)))
        rep.append(f"   growth from B = 5 to 100: rule x{g('rule')[-1] / g('rule')[0]:.2f}, rejection x{g('rejection')[-1] / g('rejection')[0]:.2f} "
                   f"(sqrt(20) = {np.sqrt(20):.2f}); rule/rejection " + " ".join(f"{v:.3f}" for v in g("rule") / g("rejection"))
                   + "; rejection/rule " + " ".join(f"{v:.2f}" for v in g("rejection") / g("rule"))
                   + "; V* " + " ".join(f"{VB[f'{fam}_{b}']['design']['Vstar']:.4f}" for b in BS))
        if fam == "lf":
            rep.append("   rule / R_m of the minimax theorem: " + " ".join(f"{v:.2f}" for v in g("rule") / np.array([VB[f"lf_{b}"]["Rm"] for b in BS]))
                       + "; Hultberg fraction at the grid ceiling " + " ".join(f"{VB[f'lf_{b}']['rules']['hultberg']['full5']:.3f}" for b in BS)
                       + ", with threshold +inf (full set) " + " ".join(f"{VB[f'lf_{b}']['rules']['hultberg']['inf5']:.3f}" for b in BS))
        if fam == "low":
            VB["max_fail_raw"] = max(VB[f"{f}_{b}"]["rules"][k]["fail_raw"] for f in ("lf", "high", "low") for b in BS
                                     for k in ("rule", "oracle", "rejection", "hultberg"))
            rep.append(f"   largest failure rate over the three families (exact threshold): {VB['max_fail_raw']:.3f}")
            mcap = {b: float(4.8 * sim_ext.r_cap(VB[f"low_{b}"]["design"]["cstar"], b) ** 2 * np.log(1 / DELTA) / VB[f"low_{b}"]["design"]["Vstar"]) for b in BS}
            rep.append("   m_cap = (24/5) r(c*)^2 log(1/delta) / V*: " + ", ".join(f"B={b}: {v:.3g}" for b, v in mcap.items()))
            VB["m_cap_low"] = mcap
    json.dump(VB, open(out / "varyB.json", "w"), indent=1)

    # ------------------------------------------------------------ vary delta (Experiment 4)
    DL = {}
    for kind in ("high", "low"):
        Z, meta = load(f"delta_{kind}"); fine = np.array(meta["fine"]); b = meta["bench"]
        dl = np.array(meta["cfg"]["deltas"]); L = np.log(1 / dl)
        first_at = lambda F, lev: [int(fine[np.argmax(f >= lev)]) if (f >= lev).any() else None for f in F]
        des = sim_ext.Design(meta["cfg"]["pA"], meta["cfg"]["piA"], meta["cfg"]["kind"]); cst = des.constants()["cstar"]
        lp, _ = sim_ext.robbins_grid(1 / (2 * (1 - ALPHA)), 1e-5)
        g_path = float(sim_ext.growth(des, ALPHA - meta["cfg"]["eta"], np.full(lp.shape, cst),
                                      np.minimum(lp, 1 / (2 * sim_ext.r_cap(cst, des.B)))).max())
        G = max(b["K_dense_grid"], g_path)          # best growth rate among the bets that Algorithm 1 uses in the limit
        DL[kind] = dict(bench=b, deltas=fl(dl), growth_pathwise_bets=g_path, growth_deployed_bets=G, K_over_G=b["K"] / G)
        for k in ("rule", "rejection", "hultberg"):
            DL[kind][k] = dict(m50=first_at(Z["frac_" + k], 0.5), m90=first_at(Z["frac_" + k], 0.9),
                               first_med=fl(np.median(Z["first_" + k].astype(float), axis=0)))
        m50 = {k: np.array(DL[kind][k]["m50"], float) for k in ("rule", "rejection", "hultberg")}
        rep.append(f"vary delta, {kind}: K = {b['K']:.4e}, quadratic = {b['quadratic']:.4e}, K/quadratic = {b['K'] / b['quadratic']:.3f}, "
                   f"dense grid/K = {b['K_dense_grid'] / b['K']:.3f}, pathwise/K = {b['K_pathwise'] / b['K']:.3f}")
        rep.append(f"   best growth rate of the deployed bets: pathwise bets at c* {g_path / b['K']:.4f} K, dense grid "
                   f"{b['K_dense_grid'] / b['K']:.4f} K, larger of the two G = {G / b['K']:.4f} K, K/G = {b['K'] / G:.3f}")
        rep.append(f"   m50 of Algorithm 1: {int(m50['rule'][0])} (delta = 0.1) to {int(m50['rule'][-1])} (delta = 1e-10); m50 K / log(1/delta): "
                   f"{m50['rule'][0] * b['K'] / L[0]:.2f} to {m50['rule'][-1] * b['K'] / L[-1]:.2f}; overhead m50 K - log(1/delta): "
                   f"{(m50['rule'] * b['K'] - L).min():.1f} to {(m50['rule'] * b['K'] - L).max():.1f} nats; rejection/rule "
                   f"{(m50['rejection'] / m50['rule']).min():.1f} to {(m50['rejection'] / m50['rule']).max():.1f}; Hultberg/rule "
                   f"{(m50['hultberg'] / m50['rule']).min():.1f} to {(m50['hultberg'] / m50['rule']).max():.1f}")
    json.dump(DL, open(out / "delta.json", "w"), indent=1)

    # ------------------------------------------------------------ tuning constants
    SN = {}; VAR = ["rule", "rule_C1.5", "rule_C6", "rule_h0.1", "rule_h0.4", "rule_w0.25", "rule_w0.75", "oracle"]
    for kind in ("high", "low"):
        Z, meta = load(f"sens_{kind}"); ck = np.array(meta["checkpoints"])
        idx = [int(np.where(ck == x)[0][0]) for x in (1000, 10000, 100000)]
        SN[kind] = {k: dict(med=fl(100 * np.median(Z[k], 0)[idx]), fail=float((Z[k] < 0).any(axis=1).mean()),
                            fail_raw=float(Z["_raw_" + k].any(axis=1).mean())) for k in VAR}
    rep.append("tuning constants: relative change of the median against the default, over 1e3, 1e4, 1e5 and both designs")
    for k in VAR[1:-1]:
        rel = np.concatenate([np.array(SN[kd][k]["med"]) / np.array(SN[kd]["rule"]["med"]) - 1 for kd in SN])
        rep.append(f"   {k:11s} min {rel.min():+.3f} max {rel.max():+.3f}")
    json.dump(SN, open(out / "sens.json", "w"), indent=1)

    # ------------------------------------------------------------ UCI datasets (Experiment 5)
    UC = {}
    for name in ("wine", "abalone", "concrete", "ccpp"):
        R = json.load(open(res / f"uci_{name}.json")); ck = R["checkpoints"]; I = R["info"]
        i3, i4, i5 = ck.index(1000), ck.index(10000), ck.index(100000)
        ln = {k: np.array(R[k]["median_len"], float) for k in ("rule", "oracle", "rejection", "hultberg")}
        ex = {k: 100 * np.array(R[k]["median"]) for k in ("rule", "oracle", "rejection", "hultberg")}
        UC[name] = dict(B=I["B"], oracle_length=2 * I["q"], n_pool=I["n_pool"], n_distinct=I["n_distinct"],
                        max_jump_pp=I["max_jump_pp"], mean_jump_pp=I["mean_jump_pp"],
                        length={k: fl(ln[k][[i4, i5]]) for k in ln}, excess_pp={k: fl(ex[k][[i4, i5]]) for k in ex},
                        full_1e3={k: float(R[k]["full"][i3]) for k in ln}, fail={k: float(R[k]["fail"]) for k in ln},
                        rule_shorter_than_rejection_pct=fl(100 * (1 - ln["rule"][[i4, i5]] / ln["rejection"][[i4, i5]])),
                        rule_shorter_than_hultberg_pct=fl(100 * (1 - ln["rule"][[i4, i5]] / ln["hultberg"][[i4, i5]])),
                        excess_ratio_1e5=dict(rejection=float(ex["rejection"][i5] / ex["rule"][i5]), hultberg=float(ex["hultberg"][i5] / ex["rule"][i5])))
        u = UC[name]
        rep.append(f"UCI {name}: B = {u['B']:.1f}, oracle length {u['oracle_length']:.2f}; lengths at 1e4 / 1e5: rule "
                   f"{u['length']['rule'][0]:.3f} / {u['length']['rule'][1]:.3f}, rejection {u['length']['rejection'][0]:.3f} / {u['length']['rejection'][1]:.3f}, "
                   f"Hultberg {u['length']['hultberg'][0]:.3f} / {u['length']['hultberg'][1]:.3f}; rule shorter than rejection by "
                   f"{u['rule_shorter_than_rejection_pct'][0]:.1f}% / {u['rule_shorter_than_rejection_pct'][1]:.1f}%, than Hultberg by "
                   f"{u['rule_shorter_than_hultberg_pct'][0]:.1f}% / {u['rule_shorter_than_hultberg_pct'][1]:.1f}%; excess ratios at 1e5: "
                   f"{u['excess_ratio_1e5']['rejection']:.2f}, {u['excess_ratio_1e5']['hultberg']:.2f}; max failure rate {max(u['fail'].values()):.2f}; "
                   f"largest jump of F_Q {u['max_jump_pp']:.2f} pp")
    json.dump(UC, open(out / "uci.json", "w"), indent=1)

    text = "\n".join(rep)
    open(out / "report.txt", "w").write(text + "\n")
    print(text)
    print(f"\nwritten: {out}/rare.json, varyB.json, delta.json, sens.json, uci.json, report.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--out", default=str(HERE.parent / "outputs"))
    a = ap.parse_args()
    main(Path(a.results), Path(a.out) / "summaries")
