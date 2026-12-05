# Sharp Excess Coverage for Anytime-Valid Prediction Under Covariate Shift: code

This repository contains the code, the data and the stored results for the numerical part of the paper
(Section 6, and the simulation details in its supplement): every simulation, every table and every figure, and the numbers quoted in
the text. The paper itself is not part of the repository.

## Quick start

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

    python reproduce.py quick     # about 2 minutes
    python reproduce.py all       # about 20 minutes

`quick` runs the tie check, the first 20 paths of every synthetic configuration and the first 2 streams
of every UCI dataset, compares them with the stored results, and rebuilds the figures, the tables and the
numbers quoted in the text from the stored results. It needs only numpy and matplotlib.

`all` reruns everything (the synthetic experiments took about 7 minutes on four cores and the UCI
experiment about 12 minutes on two), compares the new results with the stored ones, and builds the
figures, tables and numbers from the new results. It also needs scikit-learn.

Both commands end with a table that lists, for every result file, the largest absolute difference from
the stored results, and they exit with status 1 if a comparison fails. `python reproduce.py -h` lists the
single steps and their options.

## What reproduces what

| In the paper | Stored results (`code/results/`) | Rerun with | Built by `reproduce.py outputs` |
|---|---|---|---|
| Experiments 1-2: rare subgroup (figure and table) | `rare_high`, `rare_low` | `reproduce.py synthetic --only rare` | `figures/fig_rare.pdf`, `tables/table_rare.tex` |
| Experiment 3: largest weight B (figure) | `varyB_{lf,high,low}_{5,10,21,50,100}` | `reproduce.py synthetic --only varyB` | `figures/fig_varyB.pdf` |
| Experiment 4: level delta (figure) | `delta_high`, `delta_low` | `reproduce.py synthetic --only delta` | `figures/fig_delta.pdf` |
| The projection K(P,t) (table) | none: a numerical maximisation, no simulation | | `tables/table_kl.tex` |
| Experiment 5: UCI datasets (table) | `uci_<dataset>`, `uci_pool_<dataset>` | `reproduce.py uci` | `tables/table_uci.tex` |
| Tuning constants (table) | `sens_high`, `sens_low` | `reproduce.py synthetic --only sens` | `tables/table_sens.tex` |
| Deployment convention: current threshold or running minimum (table and numbers) | the stored results of Experiments 1-5 | no run of its own | `tables/table_convention.tex`, `summaries/convention.json` |
| Numbers quoted in the text of Section 6 and in the simulation details | | | `summaries/*.json`, `summaries/report.txt` |
| Tie check of the simulation details | | `reproduce.py checks` | printed |
| Monte Carlo check of the bound on the delay caused by the cap on the bets | | `reproduce.py checks --cap-bound` | printed |

The numbers of these figures and tables depend on the version of the paper. In the version with a
separate supplement they are Figure 1 and Table 1 (rare subgroup), Figure S1 (largest weight), Figure 2
(level), Table 2 (projection), Table S2 (UCI; the paper summarizes it in its section on real data),
Table S1 (tuning constants) and Table S3 (deployment convention), and the bound for the cap is
Proposition S4. In the single-file version of the same text, which numbers everything through the whole
document, they are Figure 1 and Table 1, Figure 3, Figure 2, Table 2, Table 4, Table 3 and Table 5, and
the bound for the cap is Proposition 7. (In the
draft of 3 December 2026 they were Figure 1 and Table 2, Figure 2, Figure 3, Table 3, Table 4 and
Table 5, and Proposition 3.)

In the file names, `high` is the design in which the subgroup scores in the tail, `low` the design in
which it scores low, and `lf` the least favourable family of the minimax theorem (the theorem on the
largest weight). The table files hold the rows of
the tables in LaTeX, one row per line.

New results are written to `outputs/results/`, figures to `outputs/figures/`, table rows to
`outputs/tables/` and the numbers quoted in the text to `outputs/summaries/`. The folder `outputs/` is not
tracked, and the stored results in `code/results/` are never overwritten.

## Layout

    reproduce.py            one entry point for all steps
    requirements.txt        the versions with which everything was reproduced
    code/
      sim_ext.py            synthetic designs, Algorithm 1 and the baselines, the projection K(P,t)
      run_ext.py            runs the synthetic experiments; lists the seeds and the numbers of paths
      sim_uci.py            the UCI experiment
      common.py             bet grids and the cap r(c), shared by the UCI experiment
      make_outputs.py       the figures and the rows of the tables
      summaries.py          the numbers quoted in the text
      verify.py             comparison of new results with the stored ones
      check_ties.py         exact threshold when scores are tied; the per-stream routine of the UCI experiment
      check_cap_bound.py    Monte Carlo check of the bound for the cap on the bets
      prep_uci.py           conversion of the raw UCI files to data/*.csv
      results/              the results behind the paper (see below)
    data/                   the four UCI datasets as plain CSV files, with their sources

## The stored results

`code/results/` holds the outputs of the runs that the paper reports.

* `<name>.npz` and `<name>_meta.json` for each synthetic configuration. The arrays have one row per
  path and one column per checkpoint (31 sample sizes from 100 to 100,000) and hold the excess coverage
  of the deployed set as a fraction; a negative value is a coverage failure, and 0.05 means that the
  threshold lies above the last interior point of the grid (excess 4.94 percentage points), which includes
  the full set but is not the same event. The keys are `rule` (Algorithm 1), `plugin` and `dense` (its two components run
  alone), `oracle` (the coefficient c* known), `fixed_alpha` and `fixed_1` (constant coefficients),
  `rejection` (Baseline I) and `hultberg` (Baseline II); `_nA` is the number of subgroup points seen and
  `_c` the plug-in coefficient. The simulation certifies thresholds on a grid, so these arrays describe the
  threshold of the rule rounded up to that grid. `_raw_<rule>` records, for every path and checkpoint,
  whether the unrounded threshold undercovers (its wealth at the target quantile has reached 1/delta);
  the failure rates of the rare-subgroup table are computed from these flags. In the two rare-subgroup
  files, `_inf_<rule>` records whether the unrounded threshold is +infinity (the wealth just above all
  observed scores is still below 1/delta); the column "full set" of that table is computed from these
  flags. For the delta experiment, `frac_<rule>` is the fraction of paths that
  certify the threshold with excess 1 percentage point at each of 301 sample sizes, for each of ten levels,
  and `first_<rule>` is the first such sample size on each path. The meta file records the configuration
  with its seed, the constants of the design and the checkpoints.
* `uci_<dataset>.json` (medians and other summaries over 100 streams), `uci_<dataset>.npz` (excess
  coverage and threshold of every rule on every stream at every checkpoint) and `uci_pool_<dataset>.npz`
  (score and tilt score of every point of the calibration pool, as produced by the fitted forest).

## Determinism

* **Synthetic experiments.** Path r of a configuration with seed s uses the random stream
  `numpy.random.default_rng([s, r])`. A run with fewer paths therefore reproduces the first paths of the
  stored run, which is what `quick` checks. The seeds are listed in `code/run_ext.py`.
* **UCI experiment.** The train/pool split and the forest use fixed seeds, and one generator per dataset
  draws the 100 streams one after the other, so fewer streams reproduce the first streams of the stored
  run. The fitted forest can change with the scikit-learn version. For that reason the pool of the
  paper's run is stored: `--pool stored` uses it and needs no scikit-learn, and after a run with
  `--pool fit` (the default of `uci` and `all`) the comparison reports whether the fitted pool equals the
  stored one.
* **Standard errors.** The bootstrap standard errors in `summaries/` use a fixed seed (2026). The paper's
  values came from another resampling stream; they agree with the ones here at the precision at which the
  paper quotes them.
* **Tolerance.** A comparison passes when the largest absolute difference is at most 1e-9. See the next
  section for what was observed.

## How the repository was checked

The checks below were run on 3 December 2026 on two machines, each time from a clean copy of the code.

* Machine A: Linux x86-64, 2 cores, Python 3.13.18, numpy 2.5.3, matplotlib 3.11.2, scikit-learn 1.9.1
  (the versions in `requirements.txt`).
* Machine B: Linux aarch64 (a virtual machine on an Apple-silicon Mac), 4 cores, Python 3.10.12,
  numpy 2.2.6.

1. On B, the rare-subgroup, vary-B and tuning experiments with the current code
   (`code/run_ext.py --only rare,varyB,sens`, 356 s). The excess-coverage arrays equal those of the first
   full run on B exactly (largest difference 0), and the stored failure flags `_raw_*` come from this run.
   The delta experiment was last run in full on B with the first version of the code (its part of the
   code has not changed since) and equalled the stored results exactly.
2. On A, the full UCI run with the stored pools (`reproduce.py uci --pool stored`, 696 s), with the code
   of the second commit. The stored UCI results are the output of this run. The scan for the threshold
   was widened to the whole range of the scores afterwards (see the changes since the second commit).
   With that code, the first 25 streams of every dataset were rerun on A (228 s) and equal the stored
   ones exactly, and a count on the stored results shows that none of their thresholds can change. The
   forest was last fitted in full on A with the first version of the code; that run produced the stored
   pools.
3. On A, `reproduce.py quick` (104 s): 25 of 25 comparisons passed. The synthetic paths, which were
   produced on B, were reproduced on A up to 7e-18 (the size of one unit in the last place of a value
   on the grid of excess coverages), including the failure flags. The numerically maximised projection
   that is stored with the delta experiment agreed up to 2e-11. The UCI streams agreed exactly.
4. The table rows that `make_outputs.py` writes from the stored results are identical, byte for byte, to
   the rows of the tables of the paper. The figures show the same curves as the figures of the paper;
   type sizes and line widths can differ slightly from the paper's files.
5. `summaries.py` reproduces exactly every value in the summaries that were recorded when the
   simulations of the paper were first run, apart from the bootstrap standard errors (see above).
6. On A, `reproduce.py checks --cap-bound` (20 s, first version of the code; these two scripts' inputs
   have not changed): the check of the bound for the cap gives the ratios quoted in the paper
   (1.4 to 1.5, and 3.9). The tie checks, including the two checks of the per-stream routine, were rerun
   with the current code and pass.

Not checked: `reproduce.py all` as one command (its steps were run one by one, as listed above), the
full synthetic run on machine A (only the first 20 paths of each configuration), a new forest fit with
the current code (only the stored pools), and `code/prep_uci.py` (the raw UCI downloads were not at
hand; the files in `data/` are the ones that every run used).

## Changes since the first commit

* **UCI experiment (`code/sim_uci.py`).** The inversion of the wealth now includes the largest pool score
  as a candidate: when the wealth crosses only above it, the threshold is that score and not +infinity
  (the set covers the whole pool in both cases, but its length is finite). The plug-in coefficient now
  counts every pool point whose score equals the empirical quantile as lying in the tail; before, the
  tail started at one pool row and could split a tie. Neither change affects validity. Over the 400
  streams, 37 of the 12,400 thresholds of Algorithm 1 changed (21 on Wine, 16 on Concrete), 7 of the rule
  with the oracle coefficient and 11 of rejection sampling; none changed on Abalone and CCPP or for the
  rule of Hultberg et al. In the UCI table, the median length on Wine at m = 10,000 moved from 2.99 to 2.98 and
  the median excess coverage from 3.79 to 3.77 percentage points; every other entry is unchanged.
* **Tie checks (`code/check_ties.py`).** Three checks now call the routines of the UCI experiment
  themselves: a crossing above the largest pool score, the inversion on random pools with tied scores,
  and the coefficient with pool points tied at the empirical quantile.
* **Synthetic experiments (`code/sim_ext.py`).** The failure of the unrounded threshold is now recorded
  (`_raw_<rule>`), and the rare-subgroup table reports it. Before, the failure rate was that of the threshold rounded up
  to the simulation grid, which is smaller (for Algorithm 1: 3 of 1,000 paths in each design, against 5
  and 6). All other arrays are unchanged.
* **Numbers in the text (`code/summaries.py`).** Failure rates of both kinds, and the largest growth rate
  among the bets that Algorithm 1 uses, as a fraction of the projection (quoted with the figure of the level experiment).

## Changes since the second commit

* **UCI experiment (`code/sim_uci.py`).** The scan for the threshold now covers the whole range of the
  pool scores: the candidates are -infinity and every distinct score. Before, the scan started at the
  score where F_Q = 1 - alpha - 0.2 and kept only the score just below it. When the wealth had already
  crossed further down, it returned that score, which is a valid threshold but not the infimum that
  Algorithm 1 defines. Example (check 6 of `code/check_ties.py`): ten pool scores 1, ..., 10, all 1,000
  draws at score 1; the log-wealth of Algorithm 1 is -3.29 at score 1 and 96.60 immediately to its right
  (boundary 3.00), so the threshold is 1, and the earlier scan returned 6. No stored result changes:
  the right-limit wealth is nondecreasing in the candidate, so a threshold can change only if it sits
  at the first candidate of the earlier scan, and none of the 12,400 stored thresholds of Algorithm 1,
  of the rule with the oracle coefficient or of rejection sampling does (the smallest stored threshold
  on Wine is 1.28, and the scan started at 0.68). A threshold of -infinity (the empty set) now counts
  as length zero and no longer as a full set; no stored threshold is -infinity.
* **Structure.** The computation for one stream is now a function (`stream_runner` in `code/sim_uci.py`)
  that the experiment and the checks share. The random numbers are drawn in the same order as before.
* **Tie checks (`code/check_ties.py`).** Two checks go through the per-stream routine: the example above,
  and 60 random pools whose streams are drawn from the lower part of the range, where the thresholds of
  Algorithm 1 and of rejection sampling equal the exact scan on all 120 (39 of them lie below the first
  candidate of the earlier scan).
* **README and comments.** The bound for the cap on the bets is Proposition S4 in the version of the
  paper with a supplement, and the table for the UCI datasets is Table S2 of that supplement. The labels
  that `code/summaries.py` prints and the header of `code/sim_ext.py` name the theorems by their content,
  because the numbers of the theorems changed when a theorem was added to the paper. No number changes.

## Changes since the third commit

* **Full sets in the rare-subgroup table (`code/sim_ext.py`, `code/summaries.py`, `code/make_outputs.py`).**
  The table counted a path as deploying the full set when its excess coverage on the grid was 0.05. The
  last grid point has an empty tail, so this also counted finite thresholds above the last interior grid
  point. The simulation now records, for the configurations with `record_inf` (the two rare-subgroup
  designs), whether the unrounded threshold is +infinity, in the arrays `_inf_<rule>`, and the table uses
  them. One printed entry changes: plug-in component alone, subgroup in the tail, m = 1,000: 0.66 (661 of
  1,000 paths) instead of 0.67 (665 paths at the grid ceiling). Example of the difference: Algorithm 1,
  subgroup low, m = 200: 109 paths at the grid ceiling, none with an infinite threshold.
* **Stored results.** `rare_high.npz` and `rare_low.npz` gained the eight arrays `_inf_<rule>`; their 18
  earlier arrays are unchanged bit for bit, and the meta files gained `record_inf` in the configuration.
  The new arrays come from a rerun of the two designs (1,000 paths each, 319 s on two cores) whose other arrays equal the stored ones up to 7e-18, which is one unit in
  the last place of the grid values; `code/verify.py` passes on that rerun (2 of 2 comparisons).
* **Not rerun for this change:** the other synthetic experiments and the UCI experiment, whose code path
  for a configuration without `record_inf` is unchanged.

## Changes since the fourth commit

* **Full sets in the vary-B experiment (`code/sim_ext.py`, `code/summaries.py`).** The figure for
  Experiment 3 shows, like Figure 1, the threshold rounded up to the grid, so a median of 5 points means
  that the threshold lies above the last interior grid point. For Baseline II, whether the threshold is
  +infinity depends on a path only through its number of subgroup points, so the new function
  `sim_ext.hultberg_inf` recovers this event from the stored counts `_nA`; on the two rare-subgroup designs
  it agrees with the stored `_inf_hultberg` on all 62,000 entries. `summaries.py` now records it as
  `inf5` in `varyB.json` and prints it. In the least favourable family at m = 100,000, the paths at the
  grid ceiling and with an infinite threshold are 0/0, 97/92, 414/404, 490/489 and 498/498 of 500 for
  B = 5, 10, 21, 50 and 100. No other rule reaches the grid ceiling at m = 100,000 in any family.
* **Comments.** The method notes of the two figures in `code/make_outputs.py` describe the grid ceiling
  as the captions do.
* **No result changes:** no simulation was rerun, and every stored array and figure is unchanged.

## Changes since the fifth commit

* **Deployment convention (`code/summaries.py`, `code/make_outputs.py`).** The paper reports, for every
  rule, the threshold computed at the current checkpoint. The running minimum of the thresholds is
  time-uniformly valid as well, and Hultberg et al. use it for the tightness result of their rule. The
  two scripts now compare both conventions on the stored paths, with the same convention for all rules:
  `summaries.py` writes `summaries/convention.json` and report lines that start with "convention", and
  `make_outputs.py` writes the rows of the new table to `tables/table_convention.tex`. The running
  minimum is taken over the stored checkpoints (31 per path; the 301 sample sizes in the experiment on
  delta, through the stored first certification times).
* **What it shows.** Rare subgroup, m = 100,000, median excess coverage in percentage points, current
  then running minimum: Algorithm 1 0.221 then 0.210 (subgroup in the tail) and 0.210 then 0.205
  (subgroup low); Baseline II 1.391 in all four cases; Baseline II over Algorithm 1 6.30 then 6.61 and
  6.61 then 6.77. Least favourable family: paths on which the threshold of Baseline II is +infinity,
  current / running minimum: 92 / 88, 404 / 384, 489 / 483 and 498 / 497 of 500 for B = 10, 21, 50 and
  100. Experiment on delta, subgroup in the tail, delta = 0.1: half of the paths certify at 3,844
  (current) and have certified by 3,162 (retained) for Algorithm 1; 180,132 in both cases for Baseline
  II. UCI: the median interval of Algorithm 1 is at most as long as that of each baseline at all 31
  checkpoints of all four datasets, under either convention.
* **No result changes:** no simulation was rerun, and every stored array, figure and earlier table is
  unchanged.

## Notes

* The UCI datasets are redistributed under their CC BY 4.0 licence; see `data/README.md` for the sources.
* No licence has been chosen yet for the code.
