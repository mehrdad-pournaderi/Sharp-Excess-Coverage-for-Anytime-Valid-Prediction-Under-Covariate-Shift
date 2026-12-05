"""The figures and the rows of the tables, from the outputs of run_ext.py and sim_uci.py.

Reads <results>/*.npz, <results>/*_meta.json and <results>/uci_<dataset>.json; writes fig_rare.pdf,
fig_varyB.pdf and fig_delta.pdf into <out>/figures and the table rows (LaTeX, one line per row) table_rare.tex
(rare subgroup), table_kl.tex (projection), table_uci.tex (UCI), table_sens.tex (tuning constants) and
table_convention.tex (deployment convention) into
<out>/tables. The projection table is computed here (the projection K(P,t) is maximised numerically by sim_ext.kl_benchmarks).

Usage: python code/make_outputs.py [--results DIR] [--out DIR]
       default results: code/results (the outputs behind the paper); default out: outputs
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_ext
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--results", default=str(HERE / "results"))
_ap.add_argument("--out", default=str(HERE.parent / "outputs"))
_args = _ap.parse_args()
RES = Path(_args.results)
OUT = Path(_args.out)
TAB = OUT / "tables"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
ALPHA, DELTA, PI_A = 0.05, 0.05, 0.0105

COL = {"rule": "#257de0", "oracle": "#f47230", "rejection": "#00b894", "hultberg": "#f2a600"}
LAB = {"rule": "Algorithm 1", "oracle": "oracle coefficient $c_\\star$",
       "rejection": "rejection sampling (Baseline I)", "hultberg": "Hultberg et al. (Baseline II)"}
MK = {"rule": "o", "oracle": "s", "rejection": "^", "hultberg": "D"}
LW = {"rule": 1.9, "oracle": 1.2, "rejection": 1.2, "hultberg": 1.2}
GREY = "#8a8a8a"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.grid": True,
                     "grid.color": "#e8e8e8", "grid.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400,
                     "axes.linewidth": 0.6, "axes.titlelocation": "left", "patch.linewidth": 0.6,
                     "xtick.major.size": 3.0, "xtick.major.width": 0.6, "ytick.major.size": 3.0, "ytick.major.width": 0.6})
plain = mt.FuncFormatter(lambda y, _: f"{y:g}")


def letter(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")


def load(name):
    return dict(np.load(RES / f"{name}.npz")), json.load(open(RES / f"{name}_meta.json"))


FIGS = {}

# ------------------------------------------------------------------ rare subgroup: figure and table
ORDER = [("rule", "Algorithm 1"), ("plugin", "\\quad plug-in component alone"), ("dense", "\\quad dense component alone"),
         ("oracle", "oracle coefficient $c_\\star$"), ("fixed_alpha", "fixed $c = \\alpha$"), ("fixed_1", "fixed $c = 1$"),
         ("rejection", "rejection sampling"), ("hultberg", "Hultberg et al.")]
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
rows = []
for ax, kind, lt, title, head in [(axs[0], "high", "a", "Subgroup scores in the tail ($c_\\star = 1.05$)", "subgroup scores in the tail"),
                                  (axs[1], "low", "b", "Subgroup scores low ($c_\\star = -0.003$)", "subgroup scores low")]:
    Z, meta = load(f"rare_{kind}")
    m = np.array(meta["checkpoints"]); d = meta["design"]
    ref = 100 * np.sqrt(2 * d["Vstar"] * (np.log(1 / DELTA) + np.log(np.log(m))) / m)
    ax.plot(m, ref, color=GREY, lw=1.0, label="$\\sqrt{2V_\\star(\\log(1/\\delta)+\\log\\log m)/m}$", zorder=1)
    for k in ["hultberg", "rejection", "oracle", "rule"]:
        med = 100 * np.median(Z[k], 0); q90 = 100 * np.quantile(Z[k], 0.9, axis=0)
        sel = np.arange(len(m)) % 3 == 0
        ax.plot(m, q90, color=COL[k], lw=0.8, ls=":", zorder=2)
        ax.plot(m, med, color=COL[k], lw=LW[k], label=LAB[k], zorder=3)
        ax.plot(m[sel], med[sel], MK[k], color=COL[k], ms=3.2, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.08, 8)
    ax.set_xlabel("calibration sample size $m$"); ax.set_title(title, loc="left"); letter(ax, lt)
    ax.yaxis.set_major_locator(mt.FixedLocator([0.1, 0.2, 0.5, 1, 2, 5])); ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(mt.NullFormatter())
    idx = [int(np.where(m == x)[0][0]) for x in (1000, 10000, 100000)]
    rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{head}}} ($c_\\star = {d['cstar']:.3f}$, $V_\\star = {d['Vstar']:.4f}$, "
                f"$V(\\alpha) = {d['Valpha']:.4f}$, $V(1) = {d['V1']:.4f}$)}}\\\\")
    for key, lab in ORDER:
        X = Z[key]; med = 100 * np.median(X, 0); q90 = 100 * np.quantile(X, 0.9, axis=0)
        cells = " & ".join(f"{med[i]:.2f} ({q90[i]:.2f})" for i in idx)
        rows.append(f"{lab} & {cells} & {Z['_inf_' + key][:, idx[0]].mean():.2f} & {Z['_raw_' + key].any(axis=1).mean():.3f} \\\\")
    rows.append("\\addlinespace")
axs[0].set_ylabel("excess coverage $\\Delta_m$\n(percentage points)")
h, l = axs[0].get_legend_handles_labels(); o = [4, 3, 2, 1, 0]
fig.legend([h[i] for i in o], [l[i] for i in o], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), columnspacing=1.4)
fig.subplots_adjust(left=0.1, right=0.99, top=0.9, bottom=0.3, wspace=0.08)
# Methods: fig_rare.pdf
# 1. Rare-subgroup design, 1,000 simulated calibration paths per panel (sim_ext.py, cfg_rare), alpha = delta = 0.05.
# 2. For each rule and each of 31 checkpoints, the excess coverage of the deployed threshold on each path.
# 3. Solid lines: median over paths; dotted lines: 90% quantile over paths; markers on every third checkpoint.
# 4. Grey curve: sqrt(2 V* (log(1/delta) + log log m) / m), with V* computed from the design.
# 5. Both axes logarithmic; thresholds rounded up to the grid, so a value of 5 means that the threshold lies above
#    the last interior grid point (4.94 points), which includes the full set (Table 1 counts the full set).
fig.savefig(OUT / "figures" / "fig_rare.pdf"); FIGS["fig_rare"] = fig
open(TAB / "table_rare.tex", "w").write("\n".join(rows[:-1]) + "\n")

# ------------------------------------------------------------------ figure: vary the largest weight B
BS = [5, 10, 21, 50, 100]
fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.75), sharey=True)
for ax, fam, lt, title in [(axs[0], "lf", "a", "Least favourable family"), (axs[1], "high", "b", "Rare subgroup, tail"),
                           (axs[2], "low", "c", "Rare subgroup, low")]:
    med = {k: [] for k in COL}; ref = []
    for B in BS:
        Z, meta = load(f"varyB_{fam}_{B}"); d = meta["design"]
        for k in COL:
            med[k].append(100 * np.median(Z[k][:, -1]))
        ref.append(100 * np.sqrt(2 * d["Vstar"] * (np.log(1 / DELTA) + np.log(np.log(1e5))) / 1e5))
    ax.plot(BS, ref, color=GREY, lw=1.0, label="$\\sqrt{2V_\\star(\\log(1/\\delta)+\\log\\log m)/m}$", zorder=1)
    for k in ["hultberg", "rejection", "oracle", "rule"]:
        ax.plot(BS, med[k], color=COL[k], lw=LW[k], marker=MK[k], ms=3.6, label=LAB[k], zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.15, 6.5); ax.set_xlim(4.2, 120)
    ax.xaxis.set_major_locator(mt.FixedLocator(BS)); ax.xaxis.set_major_formatter(plain); ax.xaxis.set_minor_locator(mt.NullLocator())
    ax.yaxis.set_major_locator(mt.FixedLocator([0.2, 0.5, 1, 2, 5])); ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel("largest weight $B$"); ax.set_title(title, loc="left"); letter(ax, lt)
axs[0].set_ylabel("median excess coverage\nat $m = 10^5$ (percentage points)")
h, l = axs[0].get_legend_handles_labels(); o = [4, 3, 2, 1, 0]
fig.legend([h[i] for i in o], [l[i] for i in o], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), columnspacing=1.4)
fig.subplots_adjust(left=0.1, right=0.99, top=0.89, bottom=0.34, wspace=0.08)
# Methods: fig_varyB.pdf
# 1. Three families of two-valued likelihood ratios, largest weight B in {5, 10, 21, 50, 100} (sim_ext.py, cfg_varyB).
# 2. 500 simulated paths per family and B, alpha = delta = 0.05; excess coverage of each rule at m = 100,000.
# 3. Markers and lines: median over paths. Grey curve: sqrt(2 V* (log(1/delta) + log log m) / m) at m = 100,000.
# 4. Both axes logarithmic; thresholds rounded up to the grid, so a value of 5 means that the threshold lies above
#    the last interior grid point (4.94 points), which includes the full set (summaries.py counts the full set).
fig.savefig(OUT / "figures" / "fig_varyB.pdf"); FIGS["fig_varyB"] = fig

# ------------------------------------------------------------------ figure: vary delta
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
for ax, kind, lt, title in [(axs[0], "high", "a", "Subgroup scores in the tail"), (axs[1], "low", "b", "Subgroup scores low")]:
    Z, meta = load(f"delta_{kind}")
    fine = np.array(meta["fine"]); dl = np.array(meta["cfg"]["deltas"]); L = np.log(1 / dl); b = meta["bench"]
    x = np.log10(1 / dl)
    ax.plot(x, L / b["K"], color=GREY, lw=1.0, label="first-order benchmark $\\log(1/\\delta)/\\mathcal{K}(P,t)$", zorder=1)
    ax.plot(x, L / b["quadratic"], color=GREY, lw=1.0, ls="--", label="$2V_\\star\\log(1/\\delta)/\\eta^2$", zorder=1)
    for k in ["hultberg", "rejection", "rule"]:
        F = Z["frac_" + k]
        m50 = np.array([fine[np.argmax(f >= 0.5)] if (f >= 0.5).any() else np.nan for f in F])
        ax.plot(x, m50, color=COL[k], lw=LW[k], marker=MK[k], ms=3.6, label=LAB[k], zorder=3)
    ax.set_yscale("log"); ax.set_ylim(1e3, 1.5e6); ax.set_xlim(0.5, 10.5)
    ax.xaxis.set_major_locator(mt.FixedLocator([1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"$10^{{-{int(v)}}}$"))
    ax.yaxis.set_major_locator(mt.FixedLocator([1e3, 1e4, 1e5, 1e6]))
    ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: {1e3: "1k", 1e4: "10k", 1e5: "100k", 1e6: "1M"}.get(v, "")))
    ax.yaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel("level $\\delta$"); ax.set_title(title, loc="left"); letter(ax, lt)
axs[0].set_ylabel("sample size at which half of the\npaths certify excess 1 pp")
h, l = axs[0].get_legend_handles_labels(); o = [4, 3, 2, 0, 1]
fig.legend([h[i] for i in o], [l[i] for i in o], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), columnspacing=1.4)
fig.subplots_adjust(left=0.11, right=0.99, top=0.9, bottom=0.3, wspace=0.08)
# Methods: fig_delta.pdf
# 1. Rare-subgroup design, 1,000 simulated paths per panel up to m = 1,000,000 (sim_ext.py, cfg_delta).
# 2. For each level delta = 10^-1, ..., 10^-10 and each rule: whether the threshold with excess coverage
#    1 percentage point is certified at each of 301 sample sizes.
# 3. Markers: the smallest of these sample sizes at which at least half of the paths certify it.
# 4. Grey solid line: log(1/delta) / K(P,t), with the projection K(P,t) maximised numerically over
#    coefficients and bets (weights in [0, B]); grey dashed line: 2 V* log(1/delta) / eta^2.
# 5. Sample-size axis logarithmic.
fig.savefig(OUT / "figures" / "fig_delta.pdf"); FIGS["fig_delta"] = fig

# ------------------------------------------------------------------ Table: the projection against its expansion
lines = []
for eta in (0.001, 0.002, 0.005, 0.01, 0.02):
    cells = [f"{100 * eta:g}"]
    for kind in ("high", "low"):
        b = sim_ext.kl_benchmarks(sim_ext.Design(5e-4, PI_A, kind), eta)
        cells += [f"{1e4 * b['K']:.3f}", f"{b['K'] / b['quadratic']:.2f}", f"{round(b['K_c'], 2) + 0.0:.2f}", f"{b['K_frac_of_cap']:.2f}",
                  f"{b['K_dense_grid'] / b['K']:.2f}"]
    lines.append(" & ".join(cells) + " \\\\")
open(TAB / "table_kl.tex", "w").write("\n".join(lines) + "\n")

# ------------------------------------------------------------------ Table: tuning constants
VAR = [("rule", "default ($C = 3$, $h_0 = 0.2$, split $\\frac12$)"), ("rule_C1.5", "clip $C = 1.5$"), ("rule_C6", "clip $C = 6$"),
       ("rule_h0.1", "bet grid $h_0 = 0.1$"), ("rule_h0.4", "bet grid $h_0 = 0.4$"),
       ("rule_w0.25", "pathwise share $\\frac14$"), ("rule_w0.75", "pathwise share $\\frac34$")]
S = {}
for kind in ("high", "low"):
    Z, meta = load(f"sens_{kind}"); ck = np.array(meta["checkpoints"])
    S[kind] = (Z, [int(np.where(ck == x)[0][0]) for x in (1000, 10000, 100000)])
lines = []
for key, lab in VAR:
    cells = [lab]
    for kind in ("high", "low"):
        Z, idx = S[kind]; med = 100 * np.median(Z[key], 0)
        cells += [f"{med[i]:.3f}" for i in idx]
    lines.append(" & ".join(cells) + " \\\\")
open(TAB / "table_sens.tex", "w").write("\n".join(lines) + "\n")

# ------------------------------------------------------------------ Table: UCI datasets
U = {"wine": ("Wine", "quality points"), "abalone": ("Abalone", "rings"), "concrete": ("Concrete", "MPa"),
     "ccpp": ("CCPP", "MW")}
rows = []
for name, (lab, unit) in U.items():
    R = json.load(open(RES / f"uci_{name}.json"))
    I = R["info"]
    ck = R["checkpoints"]
    i3, i4, i5 = ck.index(1000), ck.index(10000), ck.index(100000)

    def L(key, i):
        x = R[key]["median_len"][i]
        return "$\\infty$" if not np.isfinite(x) else f"{x:.2f}"

    def E(key, i):
        return f"{100*R[key]['median'][i]:.2f}"
    cells = []
    for key in ["rule", "rejection", "hultberg"]:
        cells.append(f"{L(key, i4)} & {L(key, i5)}")
    rows.append(f"{lab} ({unit}) & {I['B']:.1f} & {2*I['q']:.2f} & " + " & ".join(cells) + " \\\\")
    cells = []
    for key in ["rule", "rejection", "hultberg"]:
        cells.append(f"{E(key, i4)} & {E(key, i5)}")
    full = "/".join(f"{R[k]['full'][i3]:.2f}" for k in ["rule", "rejection", "hultberg"])
    rows.append(f"\\quad excess (pp); full sets at $10^3$: {full} & & & " + " & ".join(cells) + " \\\\")
    rows.append("\\addlinespace")
open(TAB / "table_uci.tex", "w").write("\n".join(rows[:-1]) + "\n")

# ------------------------------------------------------------------ table: deployment convention (rare subgroup)
# Median excess coverage (percentage points) at m = 10^4 and 10^5 when every rule deploys the threshold of the
# current checkpoint, and when every rule deploys the running minimum over the checkpoints seen so far.
rows = []
for kind, lab in [("high", "Subgroup scores in the tail"), ("low", "Subgroup scores low")]:
    Z, meta = load(f"rare_{kind}"); ck = np.array(meta["checkpoints"])
    idx = [int(np.where(ck == x)[0][0]) for x in (10000, 100000)]
    rows.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{lab}}}}} \\\\")
    for conv, f in [("current threshold", lambda X: X), ("running minimum", lambda X: np.minimum.accumulate(X, axis=1))]:
        med = {k: 100 * np.median(f(Z[k]), 0)[idx] for k in ["rule", "oracle", "rejection", "hultberg"]}
        cells = " & ".join(f"{med[k][0]:.3f} & {med[k][1]:.3f}" for k in med)
        rows.append(f"\\quad {conv} & {cells} & {med['rejection'][1] / med['rule'][1]:.2f} & {med['hultberg'][1] / med['rule'][1]:.2f} \\\\")
    rows.append("\\addlinespace")
open(TAB / "table_convention.tex", "w").write("\n".join(rows[:-1]) + "\n")
print("written:", ", ".join(sorted(str(p.relative_to(OUT)) for p in list((OUT / "figures").glob("fig_*.pdf")) + list(TAB.glob("table_*.tex")))))
