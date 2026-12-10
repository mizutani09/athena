#!/usr/bin/env python3
"""Compare WENO-Z fields from the prior overlay and WENO-MZ candidate."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wor221_226_20261209" /
                       "wor224_recon_rk_matrix"))
from analyze_matrix import read


def field(run):
    files = sorted(run.glob("*.uov_x_final.*.athdf"))
    if len(files) < 2:
        raise ValueError(f"{run}: need initial and final HDF")
    return files[-1]


def lambda_bounds(path):
    with h5py.File(path) as hdf:
        names = [n.decode() if isinstance(n, bytes) else str(n)
                 for n in hdf.attrs["VariableNames"]]
        values = np.asarray(hdf["user_out_var"][names.index("lambda")], dtype=float)
        return [float(np.min(values)), float(np.max(values))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_output", type=Path)
    parser.add_argument("new_output", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    old_path, new_path = field(args.old_output), field(args.new_output)
    x, old, t0, n0 = read(old_path)
    y, new, t1, n1 = read(new_path)
    if (t0, n0) != (t1, n1) or not np.array_equal(x, y):
        raise ValueError("different time, cycle, or mesh")
    result = {"time_code": t0, "cycles": n0,
              "old_hdf_sha256": hashlib.sha256(old_path.read_bytes()).hexdigest(),
              "new_hdf_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
              "old_lambda_min_max": lambda_bounds(old_path),
              "new_lambda_min_max": lambda_bounds(new_path),
              "fields": {}}
    for name in ("rho", "Tgas", "Erad", "vel1"):
        difference = np.asarray(new[name] - old[name], dtype=float)
        result["fields"][name] = {
            "max_absolute_difference": float(np.max(np.abs(difference))),
            "rms_absolute_difference": float(np.sqrt(np.mean(difference**2))),
            "old_min": float(np.min(old[name])),
            "new_min": float(np.min(new[name])),
        }
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["fields"], indent=2))


if __name__ == "__main__":
    main()
