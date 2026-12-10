#!/usr/bin/env python3
"""Compare same-workload Athena++ HDF5 field outputs across machines."""
import argparse
import json

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--first-label", default="xd")
    parser.add_argument("--second-label", default="squid")
    args = parser.parse_args()
    result = {args.first_label: args.first, args.second_label: args.second, "fields": {}}
    with h5py.File(args.first) as xd, h5py.File(args.second) as squid:
        for dataset in ("prim", "B"):
            x, y = xd[dataset], squid[dataset]
            if x.shape != y.shape:
                raise ValueError("shape mismatch for " + dataset)
            names = [v.decode() for v in xd.attrs["VariableNames"]]
            if dataset == "B":
                names = names[-3:]
            else:
                names = names[:x.shape[0]]
            for index, name in enumerate(names):
                a, b = x[index], y[index]
                delta = np.abs(a - b)
                scale = max(float(np.max(np.abs(a))), 1e-30)
                result["fields"][name] = {
                    "max_abs_delta": float(delta.max()),
                    "max_relative_to_first_peak": float(delta.max()) / scale,
                    args.first_label + "_min": float(a.min()),
                    args.second_label + "_min": float(b.min()),
                }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
