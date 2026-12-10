#!/usr/bin/env python3
"""Plot directly saved density-peak positions; no missing times are interpolated."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
rows = {}
for name in ("accepted_other_early_peaks.csv", "accepted_longchain_peaks.csv",
             "accepted_snapshot_peaks_extended.csv"):
    for raw in csv.DictReader(open(root/name)):
        cycle = int(raw["cycle"])
        x, y, z = (float(raw[k]) for k in ("rho_x_AU", "rho_y_AU", "rho_z_AU"))
        matches = []
        for level in range(25):
            dx = 375.0/2**level
            q = x/dx
            if abs(q-(round(q-0.5)+0.5)) < 1e-7:
                matches.append((level, dx))
        if len(matches) != 1:
            raise ValueError((cycle, x, matches))
        level, dx = matches[0]
        rows[cycle] = (cycle, x, y, z, level, dx)

arr = np.asarray([rows[k] for k in sorted(rows)])
cycle, x, y, z, level, dx = arr.T
r = np.sqrt(x*x+y*y+z*z)
fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.0), sharex=True)
axes[0].plot(cycle, r, ".", ms=3, label="density-peak distance")
axes[0].plot(cycle, np.sqrt(3)*dx/2, "-", lw=1.2,
             label="distance to the nearest central cell")
axes[0].set_yscale("log")
axes[0].set_ylabel("Distance from box center [AU]")
axes[0].legend(fontsize=8)
axes[1].plot(cycle, r/dx, ".", ms=3)
axes[1].axhline(np.sqrt(3)/2, color="gray", lw=1)
axes[1].set_yscale("log")
axes[1].set_ylabel("Distance / local finest cell width")
axes[1].set_xlabel("Cycle (accepted saved HDFs only)")
for ax in axes:
    ax.axvline(21000, color="tab:red", ls="--", lw=1)
    ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(root/"density_peak_drift_audit.png", dpi=180)
