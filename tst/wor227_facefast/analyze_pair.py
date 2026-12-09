#!/usr/bin/env python3
"""Compare fixed and face-fast AMR runs, including final HDF fields."""
import argparse
import json
from pathlib import Path
import re

import h5py
import numpy as np


def read_history(path):
    return np.array([[float(v) for v in line.split()]
                     for line in path.read_text().splitlines()
                     if line.strip() and not line.startswith("#")])


def run_record(path):
    log = (path / "stdout.log").read_text()
    nr = [status for status in re.findall(r"^\[NR\] status=(\S+)", log, re.M)
          if status != "dt_zero_initialization"]
    linear = [(int(n), float(r)) for n, r in re.findall(
        r"^\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=(\S+)",
        log, re.M)]
    hdf = sorted(path.glob("*.athdf"))
    histories = list(path.glob("*.hst"))
    if not hdf or len(histories) != 1 or not nr or any(s != "converged" for s in nr):
        raise ValueError(f"Incomplete or failed run: {path}")
    return {
        "newton_converged": len(nr),
        "fgmres_iterations": [n for n, _ in linear],
        "fgmres_max_true_relative_residual": max((r for _, r in linear), default=None),
        "final_hdf": str(hdf[-1]),
        "history": read_history(histories[0]),
    }


def compare_hdf(reference, candidate):
    fields = {}
    with h5py.File(reference, "r") as left, h5py.File(candidate, "r") as right:
        if set(left.keys()) != set(right.keys()):
            raise ValueError("HDF dataset names differ")
        for name in left.keys():
            a, b = left[name][()], right[name][()]
            if a.shape != b.shape:
                raise ValueError(f"HDF shape differs: {name}")
            same = bool(np.array_equal(a, b))
            if np.issubdtype(a.dtype, np.number):
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError(f"Nonfinite HDF dataset: {name}")
                delta = np.abs(a.astype(np.float64)-b.astype(np.float64))
                max_abs = float(np.max(delta))
                scale = max(float(np.max(np.abs(a))), 1.0)
                fields[name] = {"same": same, "max_abs": max_abs,
                                "max_abs_over_scale": max_abs/scale}
            else:
                fields[name] = {"same": same}
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {}
    for case in ("original", "cubic3d"):
        if not (args.job_dir / case).exists():
            continue
        runs = {arm: run_record(args.job_dir / case / arm)
                for arm in ("A1", "B1", "B2", "A2")}
        ref = runs["A1"]
        result[case] = {}
        for arm, record in runs.items():
            if record["history"].shape != ref["history"].shape:
                raise ValueError(f"History shape differs: {case}/{arm}")
            delta = np.abs(record["history"]-ref["history"])
            result[case][arm] = {
                "newton_converged": record["newton_converged"],
                "fgmres_iterations": record["fgmres_iterations"],
                "fgmres_max_true_relative_residual":
                    record["fgmres_max_true_relative_residual"],
                "history_max_abs_vs_A1": float(np.max(delta)),
                "fields_vs_A1": compare_hdf(ref["final_hdf"], record["final_hdf"]),
            }
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
