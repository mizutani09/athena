#!/usr/bin/env python3
"""Show each MHD measurement period with median and Q1–Q3 whiskers."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
OUT = HERE / "results/aggregate"
with (OUT / "mhd64_period_median_iqr.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 14:
    raise ValueError("expected two four-run periods at seven node counts")

fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
periods = (
    ("original_20261211", "Dec 11: HD then MHD", "#c65b18", 0.97),
    ("repeat_20261212", "Dec 12: MHD only", "#3366a8", 1.03),
)
nodes = (1, 2, 4, 8, 16, 32, 64)
for period, label, color, offset in periods:
    group = {int(row["nodes"]): row for row in rows if row["period"] == period}
    if set(group) != set(nodes):
        raise ValueError(f"incomplete period: {period}")
    middle = [float(group[n]["median_seconds_per_step"]) for n in nodes]
    q1 = [float(group[n]["q1_seconds_per_step"]) for n in nodes]
    q3 = [float(group[n]["q3_seconds_per_step"]) for n in nodes]
    ax.errorbar([n * offset for n in nodes], middle,
                yerr=[[m - a for m, a in zip(middle, q1)],
                      [b - m for b, m in zip(q3, middle)]],
                color=color, marker="o", capsize=3, label=label)
ax.set_xscale("log", base=2)
ax.set_xticks(nodes, [str(n) for n in nodes])
ax.set_xlabel("SQUID CPU nodes (64 MPI ranks/node)")
ax.set_ylabel("Complete timestep wall time (s)")
ax.set_title("MHD weak scaling: median and Q1–Q3, 4 allocations per period")
ax.grid(alpha=0.25)
ax.legend()
fig.savefig(OUT / "mhd64_period_median_iqr.png", dpi=170)
fig.savefig(OUT / "mhd64_period_median_iqr.pdf")
plt.close(fig)
