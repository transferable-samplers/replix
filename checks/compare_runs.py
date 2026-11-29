"""Compare two run_simulation output roots array by array (bitwise): python checks/compare_runs.py OUT_A OUT_B.

Every .npz under both roots (chunks, checkpoints) must hold the same arrays, and start.pdb / anneal_snapshot.pdb /
temperatures.txt / swap_rates.txt the same bytes (PDB REMARK lines aside: they carry the date). Exits 1 on any
difference."""

import sys
from pathlib import Path

import numpy as np

TEXT = ("start.pdb", "anneal_snapshot.pdb", "temperatures.txt", "swap_rates.txt")


def main(a, b):
    a, b = Path(a), Path(b)
    files = lambda r: sorted(p.relative_to(r) for p in r.rglob("*") if p.suffix == ".npz" or p.name in TEXT)
    fa, fb = files(a), files(b)
    bad = [f"only in one: {p}" for p in set(fa) ^ set(fb)]
    n_arrays = 0
    for p in sorted(set(fa) & set(fb)):
        if p.suffix != ".npz":
            lines = lambda f: [
                l for l in f.read_bytes().splitlines() if not l.startswith(b"REMARK")
            ]  # OpenMM's date stamp
            if lines(a / p) != lines(b / p):
                bad.append(f"{p}: bytes differ")
            continue
        with np.load(a / p) as x, np.load(b / p) as y:
            if set(x.files) != set(y.files):
                bad.append(f"{p}: keys {sorted(set(x.files) ^ set(y.files))}")
            for k in set(x.files) & set(y.files):
                n_arrays += 1
                if (
                    x[k].dtype != y[k].dtype
                    or x[k].shape != y[k].shape
                    or not np.array_equal(x[k], y[k], equal_nan=True)
                ):
                    d = (
                        np.abs(x[k].astype(float) - y[k].astype(float)).max()
                        if x[k].shape == y[k].shape and x[k].size
                        else "shape"
                    )
                    bad.append(f"{p}[{k}]: differ (max abs {d})")
    print(f"{len(fa)} / {len(fb)} files, {n_arrays} arrays compared")
    for line in bad:
        print("DIFF", line)
    print("IDENTICAL" if not bad else f"{len(bad)} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
