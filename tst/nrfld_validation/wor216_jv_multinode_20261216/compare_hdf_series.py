#!/usr/bin/env python3
"""Verify saved Athena++ HDF datasets agree at every snapshot."""
import argparse
from pathlib import Path

from compare_hdf_fields import datasets
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    aa = sorted(args.reference.glob("*.athdf"))
    bb = sorted(args.candidate.glob("*.athdf"))
    if not aa or len(aa) != len(bb):
        raise ValueError(f"snapshot count mismatch: {len(aa)} vs {len(bb)}")
    for i, (a, b) in enumerate(zip(aa, bb)):
        x, y = datasets(a), datasets(b)
        if x.keys() != y.keys() or any(not np.array_equal(x[k], y[k]) for k in x):
            raise ValueError(f"snapshot {i} differs: {a} vs {b}")
    print(f"PASS: {len(aa)} snapshots, all datasets bitwise equal")


if __name__ == "__main__":
    main()
