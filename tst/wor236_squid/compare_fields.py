#!/usr/bin/env python3
"""Compare final Athena++ HDF fields at identical physical time and mesh."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def final_file(run):
    files = sorted(run.glob("final_weak64.prim.*.athdf"))
    if not files:
        raise FileNotFoundError(run)
    return files[-1]


def compare(a_path, b_path):
    result = {"reference": str(a_path), "candidate": str(b_path), "fields": {}}
    with h5py.File(a_path) as a, h5py.File(b_path) as b:
        for key in ("Levels", "LogicalLocations"):
            if not np.array_equal(a[key][...], b[key][...]):
                raise ValueError(f"different mesh: {key}")
        if "Time" in a.attrs and "Time" in b.attrs:
            if not np.isclose(a.attrs["Time"], b.attrs["Time"], atol=0, rtol=1e-12):
                raise ValueError("different physical time")
        result["time_a"] = float(a.attrs.get("Time", float("nan")))
        result["time_b"] = float(b.attrs.get("Time", float("nan")))
        for key in ("prim", "B"):
            if a[key].shape != b[key].shape:
                raise ValueError(f"different {key} shape")
            names = a.attrs.get("VariableNames", []) if key == "prim" else []
            for component in range(a[key].shape[0]):
                sumdiff = sumref = 0.0
                maxdiff = 0.0
                minb = float("inf")
                mina = float("inf")
                for block in range(a[key].shape[1]):
                    x = a[key][component, block, ...].astype(np.float64)
                    y = b[key][component, block, ...].astype(np.float64)
                    if not np.all(np.isfinite(y)):
                        raise ValueError(f"non-finite field {key}[{component}]")
                    d = y - x
                    sumdiff += float(np.sum(d*d))
                    sumref += float(np.sum(x*x))
                    maxdiff = max(maxdiff, float(np.max(np.abs(d))))
                    mina = min(mina, float(np.min(x)))
                    minb = min(minb, float(np.min(y)))
                label = names[component].decode() if component < len(names) and isinstance(names[component], bytes) else f"{key}[{component}]"
                result["fields"][label] = {"relative_l2": (sumdiff / sumref)**0.5 if sumref else float("nan"),
                                           "max_absolute_difference": maxdiff,
                                           "reference_min": mina, "candidate_min": minb}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference_run", type=Path)
    p.add_argument("candidate_run", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = compare(final_file(args.reference_run), final_file(args.candidate_run))
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
