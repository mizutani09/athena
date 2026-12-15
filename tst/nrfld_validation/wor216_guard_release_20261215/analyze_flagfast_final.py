#!/usr/bin/env python3
"""Check final flag-cache restart and two-thread OpenMP HDF regressions."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


def equal_hdf(a, b):
    with h5py.File(a) as left, h5py.File(b) as right:
        return all(np.array_equal(left[name][...], right[name][...])
                   for name in ("user_out_var", "Levels", "LogicalLocations"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trial", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = []
    for geometry in ("static", "adaptive"):
        root = a.trial / f"flagfast_restart_{geometry}"
        assert (root / "direct/status.txt").read_text().strip() == "returncode=0"
        assert (root / "resumed/status.txt").read_text().strip() == "returncode=0"
        for resumed in sorted((root / "resumed").glob("*.athdf")):
            direct = root / "direct" / resumed.name
            rows.append(dict(comparison="direct_vs_restart", case=geometry,
                             snapshot=resumed.name, exact=equal_hdf(direct, resumed)))
    omp = a.trial / "flagfast_omp2"
    assert (omp / "status.txt").read_text().strip() == "returncode=0"
    for new in sorted(omp.glob("*.athdf")):
        index = new.stem.rsplit(".", 1)[-1]
        old = a.baseline / "release_hdf/static" / (
            f"w216_release_final_static.fields.{index}.athdf")
        rows.append(dict(comparison="omp2_vs_mpi1", case="static",
                         snapshot=new.name, exact=equal_hdf(new, old)))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "HDF pairs; all exact:", all(row["exact"] for row in rows))


if __name__ == "__main__":
    main()
