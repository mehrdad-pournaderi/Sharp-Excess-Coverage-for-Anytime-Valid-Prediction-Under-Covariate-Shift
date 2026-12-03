"""Runs the synthetic experiments of Section 6 with sim_ext.py and writes their outputs.

  rare subgroup (Experiments 1-2, Figure 1, Table 2):  1,000 paths per design
  vary B (Experiment 3, Figure 2):                     500 paths per family and B
  tuning constants (Table 5):                          500 paths per design
  vary delta (Experiment 4, Figure 3):                 1,000 paths per design, m up to 10^6

The seeds are listed in plan() below and are recorded in the *_meta.json file written next to each output.
Path r of a configuration with seed s uses the random stream numpy.random.default_rng([s, r]), so a run with
fewer paths reproduces the first paths of a longer run exactly.  The full run takes six to seven minutes on
four cores.

Usage: python code/run_ext.py [--out DIR] [--workers K] [--paths N] [--only rare,varyB,sens,delta]
       --paths N caps the number of paths of every configuration at N (for a quick check).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_ext  # noqa: E402


def plan():
    """(experiment, output name, configuration, number of paths) for every run of the paper."""
    jobs = []
    for kind, seed in (("high", 11000), ("low", 12000)):
        jobs.append(("rare", f"rare_{kind}", sim_ext.cfg_rare(kind, seed), 1000))
    for fi, fam in enumerate(("lf", "high", "low")):
        for bi, B in enumerate((5, 10, 21, 50, 100)):
            jobs.append(("varyB", f"varyB_{fam}_{B}", sim_ext.cfg_varyB(fam, B, 20000 + 100 * fi + bi), 500))
    for kind, seed in (("high", 41000), ("low", 42000)):
        jobs.append(("sens", f"sens_{kind}", sim_ext.cfg_sens(kind, seed), 500))
    for kind, seed in (("high", 31000), ("low", 32000)):
        jobs.append(("delta", f"delta_{kind}", sim_ext.cfg_delta(kind, seed), 1000))
    return jobs


def main(out, workers, paths=None, only=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with mp.Pool(workers) as pool:
        for exp, name, cfg, R in plan():
            if only and exp not in only:
                continue
            R = R if paths is None else min(R, paths)
            if exp == "delta":
                frac, first, meta = sim_ext.run_delta(cfg, R, pool)
                arrays = {**{"frac_" + k: v for k, v in frac.items()}, **{"first_" + k: v for k, v in first.items()}}
            else:
                arrays, meta = sim_ext.run(cfg, R, pool)
            np.savez_compressed(out / f"{name}.npz", **arrays)
            with open(out / f"{name}_meta.json", "w") as f:
                json.dump(meta, f, indent=1)
            print(f"{name}: {R} paths, {meta['seconds']} s", flush=True)
    print(f"synthetic runs done in {round(time.time() - t0)} s; outputs in {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE.parent / "outputs" / "results"))
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--paths", type=int, default=None)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    main(a.out, a.workers, a.paths, set(a.only.split(",")) if a.only else None)
