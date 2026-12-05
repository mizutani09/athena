#!/usr/bin/env python3
"""Compare all saved thermal-wave HDF datasets across two source trees."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

CASES = ("uniform32_final", "amr16_final", "uniform64_final", "amr32_final")


def compare(old: Path, new: Path) -> dict:
    files = 0
    datasets = 0
    differences = []
    for case in CASES:
        old_files = sorted((old/case/"output").glob("*.athdf"))
        new_files = sorted((new/case/"output").glob("*.athdf"))
        if [p.name for p in old_files] != [p.name for p in new_files]:
            differences.append(f"{case}: file list differs")
            continue
        for old_file, new_file in zip(old_files, new_files):
            files += 1
            with h5py.File(old_file) as left, h5py.File(new_file) as right:
                if set(left.keys()) != set(right.keys()):
                    differences.append(f"{case}/{old_file.name}: dataset list differs")
                    continue
                for key in left.keys():
                    datasets += 1
                    a, b = left[key][()], right[key][()]
                    if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
                        differences.append(f"{case}/{old_file.name}/{key}: shape or type differs")
                    elif a.dtype.kind in "fc":
                        if not np.array_equal(a, b, equal_nan=True):
                            differences.append(f"{case}/{old_file.name}/{key}: values differ")
                    elif not np.array_equal(a, b):
                        differences.append(f"{case}/{old_file.name}/{key}: values differ")
    old_summary = json.loads((old/"summary.json").read_text())
    new_summary = json.loads((new/"summary.json").read_text())
    return {"old": str(old), "new": str(new), "cases": len(CASES),
            "hdf_files": files, "datasets": datasets,
            "analysis_equal": old_summary.get("amr_uniform_comparison")
                              == new_summary.get("amr_uniform_comparison"),
            "differences": differences, "passed": not differences}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.old, args.new)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")
    raise SystemExit(0 if result["passed"] and result["analysis_equal"] else 1)
