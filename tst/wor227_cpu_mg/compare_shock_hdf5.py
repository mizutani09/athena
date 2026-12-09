#!/usr/bin/env python3
"""Compare end-cycle shock HDF5 datasets across A1/B1/B2/A2 runs."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def datasets(path):
    with h5py.File(path) as source:
        return {name: source[name][()]
                for name in source if isinstance(source[name], h5py.Dataset)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"job": args.job.name, "comparisons": {}}
    for kind in ("prim_x", "uov_x"):
        files = {}
        for label in ("A1", "B1", "B2", "A2"):
            matches = list((args.job / "runs" / label).glob(f"*.{kind}.00001.athdf"))
            if len(matches) != 1:
                raise SystemExit(f"Expected one {kind} end-cycle file in {label}")
            files[label] = matches[0]
        reference = datasets(files["A1"])
        for label, path in files.items():
            fields = datasets(path)
            if fields.keys() != reference.keys():
                raise SystemExit(f"Dataset names differ in {path}")
            if any(fields[name].shape != reference[name].shape or
                   fields[name].dtype != reference[name].dtype for name in reference):
                raise SystemExit(f"Dataset shape or type differs in {path}")
            if any(not np.isfinite(value).all() for value in fields.values()
                   if np.issubdtype(value.dtype, np.number)):
                raise SystemExit(f"Nonfinite dataset in {path}")
            max_abs = 0.0
            max_scaled = 0.0
            different = []
            for name, baseline in reference.items():
                candidate = fields[name]
                if np.array_equal(baseline, candidate):
                    continue
                different.append(name)
                difference = np.abs(baseline.astype(float) - candidate.astype(float))
                scale = max(float(np.max(np.abs(baseline))), 1.0e-300)
                max_abs = max(max_abs, float(np.max(difference)))
                max_scaled = max(max_scaled, float(np.max(difference)) / scale)
            result["comparisons"][f"{kind}_{label}"] = {
                "dataset_count": len(reference), "different_datasets": different,
                "max_absolute_difference": max_abs,
                "max_difference_over_reference_max": max_scaled}
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
