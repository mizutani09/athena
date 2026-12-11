#!/usr/bin/env python3
"""Plot complete-step time and weak-scaling efficiency for the 64-rank series."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
out = here / "results/aggregate"
rows = list(csv.DictReader((out / "series64_summary.csv").open()))
labels = {"hd": "HD", "mhd": "MHD", "mhd_fld": "MHD+FLD"}
colors = {"hd": "#1f77b4", "mhd": "#d2691e", "mhd_fld": "#2e8b57"}
fig, (time_ax, efficiency_ax) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
nodes = sorted({int(row["nodes"]) for row in rows})
for variant in labels:
    group = sorted((row for row in rows if row["variant"] == variant),
                   key=lambda row: int(row["nodes"]))
    x = [int(row["nodes"]) for row in group]
    mean = [float(row["mean_seconds_per_step"]) for row in group]
    lower = [value - float(row["min_seconds_per_step"]) for value, row in zip(mean, group)]
    upper = [float(row["max_seconds_per_step"]) - value for value, row in zip(mean, group)]
    efficiency = [100 * float(row["weak_efficiency_vs_n1_mean"]) for row in group]
    time_ax.errorbar(x, mean, yerr=[lower, upper], marker="o", capsize=3,
                     color=colors[variant], label=labels[variant])
    efficiency_ax.plot(x, efficiency, marker="o", color=colors[variant],
                       label=labels[variant])
for ax in (time_ax, efficiency_ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(nodes, [str(n) for n in nodes])
    ax.set_xlabel("SQUID CPU nodes (64 MPI ranks/node)")
    ax.grid(alpha=0.25)
time_ax.set_yscale("log")
time_ax.set_ylabel("Complete timestep wall time (s)")
time_ax.set_title("Mean and full range, all valid runs")
efficiency_ax.set_ylabel("Weak-scaling efficiency vs 1 node (%)")
efficiency_ax.set_title("Efficiency from arithmetic means")
efficiency_ax.axhline(100, color="black", linewidth=0.7, alpha=0.5)
time_ax.legend()
fig.suptitle("SQUID 64 ranks/node, one 64³ MeshBlock/rank")
fig.savefig(out / "series64_scaling.png", dpi=170)
fig.savefig(out / "series64_scaling.pdf")
plt.close(fig)
