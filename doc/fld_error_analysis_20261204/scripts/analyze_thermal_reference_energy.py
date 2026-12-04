#!/usr/bin/env python3
"""Bound radiation-energy correction to the thermal-wave similarity assumption."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def inspect(path):
    with h5py.File(path) as h:
        names = [v.decode() if isinstance(v, bytes) else v for v in h.attrs["VariableNames"]]
        a = h["user_out_var"]
        ti, ri, gi = (names.index(name) for name in ("Tgas", "Erad", "egas"))
        tmax = rmax = 0.0
        rsum = gsum = 0.0
        front_ratios = []
        for block in range(a.shape[1]):
            temp = np.asarray(a[ti, block], dtype=np.float64)
            rad = np.asarray(a[ri, block], dtype=np.float64)
            gas = np.asarray(a[gi, block], dtype=np.float64)
            tmax = max(tmax, float(temp.max()))
            rmax = max(rmax, float((rad / gas).max()))
            rsum += float(rad.sum())
            gsum += float(gas.sum())
            front = (temp >= 9) & (temp <= 11)
            front_ratios.extend((rad[front] / gas[front]).tolist())
        return {
            "file": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "time_s": float(h.attrs["Time"]),
            "max_Tgas_K": tmax,
            "max_Erad_over_egas": rmax,
            "sum_Erad_over_sum_egas": rsum / gsum,
            "front_Tgas_range_K": [9, 11],
            "front_cell_count": len(front_ratios),
            "front_Erad_over_egas_median": float(np.median(front_ratios)) if front_ratios else None,
            "front_Erad_over_egas_max": float(np.max(front_ratios)) if front_ratios else None,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--final", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = {"initial": inspect(a.initial), "final": inspect(a.final)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "thermal_reference_energy_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
