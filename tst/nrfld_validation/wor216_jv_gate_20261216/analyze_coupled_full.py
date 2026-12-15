#!/usr/bin/env python3
"""Compare gas primitive variables and radiation in a coupled FLD A/B run."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


def read(path):
    with h5py.File(path) as h:
        names = [x.decode() if isinstance(x, bytes) else x
                 for x in h.attrs["VariableNames"]]
        return (float(h.attrs["Time"]), names, h["hydro"][...],
                h["Levels"][...], h["LogicalLocations"][...])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    base = sorted((args.root / "base").glob("*.athdf"))
    if len(base) != 2:
        raise ValueError("expected initial and final HDF")
    rows = []
    for mode in ("base", "jv", "face", "fast3", "gate"):
        if not (args.root / mode).is_dir():
            continue
        files = sorted((args.root / mode).glob("*.athdf"))
        if len(files) != len(base):
            raise ValueError(f"incomplete snapshots: {mode}")
        for pa, pb in zip(base, files):
            ta, names, a, la, xa = read(pa)
            tb, names_b, b, lb, xb = read(pb)
            if ta != tb or names != names_b or not np.array_equal(la, lb) or not np.array_equal(xa, xb):
                raise ValueError(f"incompatible HDF: {mode}")
            for n, name in enumerate(names):
                diff = np.abs(a[n] - b[n])
                rows.append({"mode": mode, "time": ta, "field_index": n,
                             "field": name, "bitwise": np.array_equal(a[n], b[n]),
                             "Linf_difference": float(diff.max()),
                             "min": float(b[n].min()), "max": float(b[n].max())})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows; all bitwise = {all(r['bitwise'] for r in rows)}")


if __name__ == "__main__":
    main()
