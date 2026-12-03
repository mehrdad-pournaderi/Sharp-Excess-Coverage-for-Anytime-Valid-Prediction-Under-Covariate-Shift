# Sharp Excess Coverage for Anytime-Valid Prediction Under Covariate Shift: code

This repository contains the code, the data and the stored results for the numerical part of the paper
(Section 6 and Appendix D): every simulation, every table and every figure, and the numbers quoted in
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
| Experiments 1-2, Figure 1, Table 2 (rare subgroup) | `rare_high`, `rare_low` | `reproduce.py synthetic --only rare` | `figures/fig_rare.pdf`, `tables/table_rare.tex` |
| Experiment 3, Figure 2 (largest weight B) | `varyB_{lf,high,low}_{5,10,21,50,100}` | `reproduce.py synthetic --only varyB` | `figures/fig_varyB.pdf` |
| Experiment 4, Figure 3 (level delta) | `delta_high`, `delta_low` | `reproduce.py synthetic --only delta` | `figures/fig_delta.pdf` |
| Table 3 (the projection K(P,t)) | none: a numerical maximisation, no simulation | | `tables/table_kl.tex` |
| Experiment 5, Table 4 (UCI datasets) | `uci_<dataset>`, `uci_pool_<dataset>` | `reproduce.py uci` | `tables/table_uci.tex` |
| Table 5 (tuning constants) | `sens_high`, `sens_low` | `reproduce.py synthetic --only sens` | `tables/table_sens.tex` |
| Numbers quoted in the text of Section 6 and Appendix D | | | `summaries/*.json`, `summaries/report.txt` |
| Tie check of Appendix D | | `reproduce.py checks` | printed |
| Monte Carlo check of Proposition 3 (Section 5.2) | | `reproduce.py checks --cap-bound` | printed |

In the file names, `high` is the design in which the subgroup scores in the tail, `low` the design in
which it scores low, and `lf` the least favourable family of Theorem 6. The table files hold the rows of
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
      make_outputs.py       Figures 1-3 and the rows of Tables 2-5
      summaries.py          the numbers quoted in the text
      verify.py             comparison of new results with the stored ones
      check_ties.py         exact threshold when scores are tied
      check_cap_bound.py    Monte Carlo check of Proposition 3
      prep_uci.py           conversion of the raw UCI files to data/*.csv
      results/              the results behind the paper (see below)
    data/                   the four UCI datasets as plain CSV files, with their sources

## The stored results

`code/results/` holds the outputs of the runs that the paper reports.

* `<name>.npz` and `<name>_meta.json` for each synthetic configuration. The arrays have one row per
  path and one column per checkpoint (31 sample sizes from 100 to 100,000) and hold the excess coverage
  of the deployed set as a fraction; 0.05 means that the full set is deployed, and a negative value is a
  coverage failure. The keys are `rule` (Algorithm 1), `plugin` and `dense` (its two components run
  alone), `oracle` (the coefficient c* known), `fixed_alpha` and `fixed_1` (constant coefficients),
  `rejection` (Baseline I) and `hultberg` (Baseline II); `_nA` is the number of subgroup points seen and
  `_c` the plug-in coefficient. For the delta experiment, `frac_<rule>` is the fraction of paths that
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

The checks below were run on 3 December 2026 on two machines.

* Machine A: Linux x86-64, 2 cores, Python 3.13.18, numpy 2.5.3, matplotlib 3.11.2, scikit-learn 1.9.1
  (the versions in `requirements.txt`). The stored UCI results were produced here.
* Machine B: Linux aarch64 (a virtual machine on an Apple-silicon Mac), 4 cores, Python 3.10.12,
  numpy 2.2.6. The stored synthetic results were produced here.

What was run, each time from a clean copy of the code:

1. On B, the full synthetic run (`code/run_ext.py`, 391 s). All 21 result files equal the stored ones;
   the largest difference is 0.
2. On A, the full UCI run with the forest fitted (`reproduce.py uci`, 739 s). The summaries equal those
   of the run behind Table 4 of the paper; the largest difference is 0.
3. On A, `reproduce.py quick` (104 s): 25 of 25 comparisons passed. The synthetic paths, which were
   produced on B, were reproduced on A up to 7e-18 (the size of one unit in the last place of a value
   on the grid of excess coverages). The numerically maximised projection that is stored with the delta
   experiment agreed up to 2e-11. The UCI streams agreed exactly.
4. The table rows that `make_outputs.py` writes from the stored results are identical, byte for byte, to
   the rows of Tables 2-5 of the paper. The figures show the same curves as Figures 1-3 of the paper;
   type sizes and line widths can differ slightly from the paper's files.
5. `summaries.py` reproduces exactly every value in the summaries that were recorded when the
   simulations of the paper were run, apart from the bootstrap standard errors (see above).
6. On A, `reproduce.py checks --cap-bound` (20 s): the tie check passes, and the check of Proposition 3
   gives the ratios quoted in Section 5.2 of the paper (1.4 to 1.5, and 3.9).

Not checked: `reproduce.py all` as one command (its steps were run one by one, as listed above), the
full synthetic run on machine A (only the first 20 paths of each configuration), and `code/prep_uci.py`
(the raw UCI downloads were not at hand; the files in `data/` are the ones that every run used).

## Notes

* The UCI datasets are redistributed under their CC BY 4.0 licence; see `data/README.md` for the sources.
* No licence has been chosen yet for the code.
