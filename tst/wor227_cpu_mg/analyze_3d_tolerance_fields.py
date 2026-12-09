#!/usr/bin/env python3
"""Compare final HDF fields for three inner FGMRES tolerances."""
import argparse
import json
from pathlib import Path
import re

import h5py
import numpy as np


def hdf(path):
    files = sorted(path.glob("*.athdf"))
    if not files:
        raise ValueError(f"Missing HDF output: {path}")
    return files[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = {arm: args.job_dir / arm for arm in ("A1", "B1", "C1")}
    result = {}
    with h5py.File(hdf(paths["A1"]), "r") as baseline:
        for arm, path in paths.items():
            log = (path / "stdout.log").read_text()
            newton = re.findall(r"^\[NR\] status=converged", log, re.M)
            linear = [(int(n), float(r)) for n, r in re.findall(
                r"^\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=(\S+)",
                log, re.M)]
            if len(newton) != 20 or len(linear) < 20:
                raise ValueError(f"Failed or incomplete solve: {arm}")
            fields = {}
            with h5py.File(hdf(path), "r") as trial:
                if set(baseline.keys()) != set(trial.keys()):
                    raise ValueError(f"Dataset names differ: {arm}")
                for name in baseline.keys():
                    a, b = baseline[name][()], trial[name][()]
                    if a.shape != b.shape:
                        raise ValueError(f"Dataset shape differs: {arm}/{name}")
                    if np.issubdtype(a.dtype, np.number):
                        if not np.isfinite(a).all() or not np.isfinite(b).all():
                            raise ValueError(f"Nonfinite field: {arm}/{name}")
                        delta = np.abs(a.astype(np.float64)-b.astype(np.float64))
                        max_abs = float(np.max(delta))
                        scale = max(float(np.max(np.abs(a))), 1.0)
                        fields[name] = {"max_abs": max_abs,
                                        "max_abs_over_scale": max_abs/scale}
                        if name == "prim":
                            names = [v.decode() for v in baseline.attrs["VariableNames"]]
                            fields[name]["components"] = {}
                            for index, component in enumerate(names):
                                aa = a[index].astype(np.float64)
                                bb = b[index].astype(np.float64)
                                component_abs = float(np.max(np.abs(aa-bb)))
                                component_scale = max(float(np.max(np.abs(aa))), 1.0e-30)
                                fields[name]["components"][component] = {
                                    "max_abs": component_abs,
                                    "max_abs_over_component_scale":
                                        component_abs/component_scale}
                    else:
                        fields[name] = {"equal": bool(np.array_equal(a, b))}
            result[arm] = {"newton_converged": len(newton),
                           "fgmres_iterations": [n for n, _ in linear],
                           "max_true_relative_linear_residual": max(r for _, r in linear),
                           "fields_vs_A1": fields}
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
