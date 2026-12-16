#!/usr/bin/env python3
"""Compare every numeric dataset in two Athena++ HDF snapshots."""
import argparse
import h5py
import numpy as np


def datasets(path):
    out = {}
    with h5py.File(path) as f:
        f.visititems(lambda name, obj: out.update({name: obj[()]})
                     if isinstance(obj, h5py.Dataset) else None)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference")
    p.add_argument("candidate")
    args = p.parse_args()
    a, b = datasets(args.reference), datasets(args.candidate)
    if a.keys() != b.keys():
        raise ValueError(f"different datasets: {a.keys() ^ b.keys()}")
    all_equal = True
    for name in sorted(a):
        x, y = a[name], b[name]
        equal = x.shape == y.shape and np.array_equal(x, y)
        all_equal &= equal
        max_abs = (np.max(np.abs(x - y)) if x.shape == y.shape and x.size
                   and np.issubdtype(x.dtype, np.number) else float("nan"))
        print(name, "equal", equal, "max_abs", max_abs)
    if not all_equal:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
