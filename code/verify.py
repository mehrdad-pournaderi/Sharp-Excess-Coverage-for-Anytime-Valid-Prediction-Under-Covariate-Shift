"""Compares new outputs with the stored results behind the paper (code/results).

Synthetic experiments: every per-path array is compared on the paths that both runs have (path r always
uses the same random stream, so a run with fewer paths reproduces the first paths of the stored run).
Arrays that are averages over paths (frac_* of the delta experiment) are compared only when the numbers
of paths agree.  UCI: the pool (scores and tilt scores), the per-stream arrays on the common streams, and
the summaries when the numbers of streams agree.

A comparison passes when the largest absolute difference is at most 1e-9 and infinite entries agree.
Exit status 1 if a comparison fails or nothing could be compared.

Usage: python code/verify.py [--new DIR] [--ref DIR]
       default new: outputs/results; default ref: code/results
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-9


def diff(a, b):
    """largest absolute difference; inf if shapes or non-finite entries disagree."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.shape != b.shape:
        return np.inf
    fa, fb = np.isfinite(a), np.isfinite(b)
    if not np.array_equal(fa, fb) or not np.array_equal(a[~fa], b[~fb], equal_nan=True):
        return np.inf
    return float(np.abs(a[fa] - b[fa]).max()) if fa.any() else 0.0


def leaves(x, prefix=""):
    """numeric leaves of nested dicts and lists, as {path: array}."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(leaves(v, f"{prefix}{k}."))
        return out
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], (dict, list, tuple)):
        out = {}
        for i, v in enumerate(x):
            out.update(leaves(v, f"{prefix}{i}."))
        return out
    try:
        return {prefix[:-1]: np.asarray(x, float)}
    except (TypeError, ValueError):
        return {}


def diff_tree(a, b):
    la, lb = leaves(a), leaves(b)
    if set(la) != set(lb):
        return np.inf
    return max([diff(la[k], lb[k]) for k in la], default=0.0)


def main(new, ref):
    rows = []                                             # (name, what was compared, largest difference)
    for meta_ref in sorted(ref.glob("*_meta.json")):
        name = meta_ref.name[:-len("_meta.json")]
        if not (new / f"{name}.npz").exists():
            rows.append((name, "not run", None)); continue
        mr, mn = json.load(open(meta_ref)), json.load(open(new / f"{name}_meta.json"))
        zr, zn = np.load(ref / f"{name}.npz"), np.load(new / f"{name}.npz")
        d = 0.0 if mr["cfg"] == mn["cfg"] else np.inf
        for key in ("design", "checkpoints", "fine", "bench"):
            if key in mr:
                d = max(d, diff_tree(mr[key], mn.get(key)))
        if set(zr.files) != set(zn.files):
            d = np.inf
        n = min(mr["R"], mn["R"]); skipped = 0
        for k in zr.files:
            if d == np.inf:
                break
            if k.startswith("frac_"):
                if mr["R"] == mn["R"]:
                    d = max(d, diff(zr[k], zn[k]))
                else:
                    skipped += 1
            else:
                d = max(d, diff(zr[k][:n], zn[k][:n]))
        what = f"{n} of {mr['R']} paths, {len(zr.files) - skipped} arrays" + (f" ({skipped} averages skipped)" if skipped else "")
        rows.append((name, what, d))
    for name in ("wine", "abalone", "concrete", "ccpp"):
        if not (new / f"uci_{name}.json").exists():
            rows.append((f"uci_{name}", "not run", None)); continue
        jr, jn = json.load(open(ref / f"uci_{name}.json")), json.load(open(new / f"uci_{name}.json"))
        if (new / f"uci_pool_{name}.npz").exists():
            pr, pn = np.load(ref / f"uci_pool_{name}.npz"), np.load(new / f"uci_pool_{name}.npz")
            dp = max(diff(pr[k], pn[k]) for k in pr.files)
            rows.append((f"uci_pool_{name}", "fitted pool against the stored pool" +
                         ("" if dp <= TOL else " (the forest differs, e.g. another scikit-learn version: use --pool stored)"), dp))
        d = diff_tree(jr["info"], jn["info"])
        zr, zn = np.load(ref / f"uci_{name}.npz"), np.load(new / f"uci_{name}.npz")
        n = min(jr["streams"], jn["streams"])
        for k in zr.files:
            d = max(d, diff(zr[k][:n], zn[k][:n]))
        what = f"{n} of {jr['streams']} streams, {len(zr.files)} arrays"
        if jr["streams"] == jn["streams"]:
            d = max(d, diff_tree(jr, jn)); what += ", summaries"
        rows.append((f"uci_{name}", what, d))
    w = max(len(r[0]) for r in rows)
    bad = 0; done = 0
    for name, what, d in rows:
        if d is None:
            print(f"{name:{w}s}  -     {what}")
            continue
        done += 1; ok = d <= TOL; bad += not ok
        print(f"{name:{w}s}  {'ok  ' if ok else 'FAIL'}  largest difference {d:.1e}  ({what})")
    print(f"\n{done - bad} of {done} comparisons passed" + (f"; {len(rows) - done} not run" if len(rows) > done else ""))
    return 0 if (done and not bad) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", default=str(HERE.parent / "outputs" / "results"))
    ap.add_argument("--ref", default=str(HERE / "results"))
    a = ap.parse_args()
    sys.exit(main(Path(a.new), Path(a.ref)))
