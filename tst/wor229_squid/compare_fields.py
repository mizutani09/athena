#!/usr/bin/env python3
"""Compare same-workload Athena++ HDF5 field outputs across machines."""
import json
import sys

import h5py
import numpy as np


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_fields.py XD.athdf SQUID.athdf")
    result = {"xd": sys.argv[1], "squid": sys.argv[2], "fields": {}}
    with h5py.File(sys.argv[1]) as xd, h5py.File(sys.argv[2]) as squid:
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
                    "max_relative_to_xd_peak": float(delta.max()) / scale,
                    "xd_min": float(a.min()),
                    "squid_min": float(b.min()),
                }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
