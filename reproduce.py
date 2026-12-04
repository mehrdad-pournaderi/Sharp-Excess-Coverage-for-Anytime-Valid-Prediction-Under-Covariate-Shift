"""One entry point for reproducing the numerical results of the paper.

  python reproduce.py quick      a check in about two minutes: the tie check, the first 20 paths of every
                                 synthetic configuration and the first 2 streams of every UCI dataset (stored
                                 pools), compared with the stored results; figures, tables and the numbers
                                 quoted in the text are then rebuilt from the stored results
  python reproduce.py all        the full reproduction: every run of the paper (about 7 minutes for the
                                 synthetic experiments on four cores and 12 minutes for the UCI experiment
                                 on two), compared with the stored results; figures, tables and numbers
                                 from the new runs

Single steps:
  python reproduce.py checks     [--cap-bound]            tie check; with --cap-bound also the check of the bound for the cap
  python reproduce.py synthetic  [--paths N] [--only rare,varyB,sens,delta]
  python reproduce.py uci        [--streams N] [--pool fit|stored]
  python reproduce.py verify     [--results DIR]          compare DIR (default outputs/results) with code/results
  python reproduce.py outputs    [--results DIR]          figures, tables, numbers from DIR (default code/results)

Common options: --workers K (default: min(4, number of cores)).  New results go to outputs/results, figures
to outputs/figures, table rows to outputs/tables and the numbers quoted in the text to outputs/summaries.
The stored results in code/results are never overwritten.
"""
import argparse
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
NEW = ROOT / "outputs" / "results"
DATASETS = ("wine", "abalone", "concrete", "ccpp")


def sh(*args, check=True):
    print("\n$ python " + " ".join(str(a) for a in args), flush=True)
    r = subprocess.run([sys.executable, *[str(a) for a in args]], cwd=ROOT)
    if r.returncode and check:
        sys.exit(r.returncode)
    return r.returncode


def _uci_one(job):
    sys.path.insert(0, str(CODE))
    import sim_uci
    name, streams, pool, out = job
    sim_uci.run_and_save(name, streams, "original", pool, out)
    return name


def uci(streams, pool, workers):
    print(f"\nUCI experiment: {streams} streams per dataset, pool = {pool}", flush=True)
    t0 = time.time()
    jobs = [(n, streams, pool, str(NEW)) for n in DATASETS]
    with mp.Pool(min(workers, len(jobs))) as p:
        for name in p.imap_unordered(_uci_one, jobs):
            print(f"uci_{name}: done after {round(time.time() - t0)} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["quick", "all", "checks", "synthetic", "uci", "verify", "outputs"])
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--paths", type=int, default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--streams", type=int, default=100)
    ap.add_argument("--pool", choices=["fit", "stored"], default="fit")
    ap.add_argument("--results", default=None)
    ap.add_argument("--cap-bound", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    status = 0

    def synthetic(paths, only=None):
        args = [CODE / "run_ext.py", "--out", NEW, "--workers", a.workers]
        if paths:
            args += ["--paths", paths]
        if only:
            args += ["--only", only]
        sh(*args)

    def outputs(results):
        sh(CODE / "make_outputs.py", "--results", results, "--out", ROOT / "outputs")
        sh(CODE / "summaries.py", "--results", results, "--out", ROOT / "outputs")

    if a.step == "checks":
        sh(CODE / "check_ties.py")
        if a.cap_bound:
            sh(CODE / "check_cap_bound.py")
    elif a.step == "synthetic":
        synthetic(a.paths, a.only)
    elif a.step == "uci":
        uci(a.streams, a.pool, a.workers)
    elif a.step == "verify":
        sh(CODE / "verify.py", "--new", a.results or NEW)
    elif a.step == "outputs":
        outputs(a.results or CODE / "results")
    elif a.step == "quick":
        sh(CODE / "check_ties.py")
        synthetic(a.paths or 20)
        uci(2, "stored", a.workers)
        status = sh(CODE / "verify.py", "--new", NEW, check=False)
        outputs(CODE / "results")
    elif a.step == "all":
        sh(CODE / "check_ties.py")
        synthetic(None)
        uci(100, a.pool, a.workers)
        status = sh(CODE / "verify.py", "--new", NEW, check=False)
        outputs(NEW)
    print(f"\n{a.step}: finished in {round(time.time() - t0)} s", flush=True)
    if status:
        print("the comparison with the stored results failed (see the table above)", flush=True)
    sys.exit(status)


if __name__ == "__main__":
    main()
