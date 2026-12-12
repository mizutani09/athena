#!/usr/bin/env python3
"""Plot eight-run SQUID MHD weak scaling using medians and Q1–Q3 only."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
OUT = HERE / "results/aggregate"
with (OUT / "mhd64_combined_median_iqr.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 7 or any(int(row["runs"]) != 8 for row in rows):
    raise ValueError("expected seven eight-run node groups")
nodes = [int(row["nodes"]) for row in rows]


def values(prefix):
    center = [float(row[f"median_{prefix}"]) for row in rows]
    q1 = [float(row[f"q1_{prefix}"]) for row in rows]
    q3 = [float(row[f"q3_{prefix}"]) for row in rows]
    return center, [[c - a for c, a in zip(center, q1)],
                    [b - c for c, b in zip(center, q3)]]


fig, (time_ax, throughput_ax) = plt.subplots(1, 2, figsize=(9.6, 4), layout="constrained")
time, time_err = values("seconds_per_step")
rate, rate_err = values("throughput_mzone_s_rank")
time_ax.errorbar(nodes, time, yerr=time_err, color="#c65b18", marker="o", capsize=3)
throughput_ax.errorbar(nodes, rate, yerr=rate_err, color="#3366a8", marker="o", capsize=3)
for ax in (time_ax, throughput_ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(nodes, [str(n) for n in nodes])
    ax.set_xlabel("SQUID CPU nodes (64 MPI ranks/node)")
    ax.grid(alpha=0.25)
time_ax.set_ylabel("Complete timestep wall time (s)")
throughput_ax.set_ylabel("Throughput (MZone/s/rank)")
fig.suptitle("MHD weak scaling: 8 independent allocations per size, median and Q1–Q3")
fig.savefig(OUT / "mhd64_combined_median_iqr.png", dpi=170)
fig.savefig(OUT / "mhd64_combined_median_iqr.pdf")
plt.close(fig)
