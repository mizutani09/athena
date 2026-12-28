#!/usr/bin/env python3
"""Summarize the short static pressure-equilibrium regression."""
import csv
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent / "static_short_runs"
rows = []
for mode in "ABC":
    path = next((ROOT / mode).glob("*.prim_final.00001.athdf"))
    with h5py.File(path) as f:
        state = f["prim"][:]
        velocity = np.sqrt(np.sum(state[2:5] ** 2, axis=0))
        ptot = state[1] + state[5] / 3.0
        rows.append(dict(mode=mode, cycles=int(f.attrs["NumCycles"]),
            max_velocity=float(np.max(velocity)),
            ptot_relative_range=float(np.ptp(ptot) / np.mean(ptot)),
            min_density=float(np.min(state[0])),
            min_Er=float(np.min(state[5]))))
with (ROOT.parent / "static_metrics.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(row)
