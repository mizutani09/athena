#!/usr/bin/env python3
"""Plot medians with Q1–Q3 whiskers for the SQUID 64-rank/node series."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
out = here / "results/aggregate"
with (out / "series64_rank0_runs.csv").open() as f:
    runs = list(csv.DictReader(f))
groups = defaultdict(list)
for row in runs:
    groups[int(row["nodes"]), row["variant"]].append(float(row["wall_seconds_per_step"]))
nodes = sorted({key[0] for key in groups})
labels = {"hd": "HD", "mhd": "MHD", "mhd_fld": "MHD+FLD"}
colors = {"hd": "#1f77b4", "mhd": "#d2691e", "mhd_fld": "#2e8b57"}

fig, (time_ax, efficiency_ax) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
figure_data = []
for variant in labels:
    x = [n for n in nodes if (n, variant) in groups]
    baseline = median(groups[1, variant])
    middle, q1, q3 = [], [], []
    eff_middle, eff_q1, eff_q3 = [], [], []
    for n in x:
        values = sorted(groups[n, variant])
        if len(values) != 4:
            raise ValueError(f"expected four runs at {n} {variant}")
        center = median(values)
        lower, _, upper = quantiles(values, n=4, method="inclusive")
        middle.append(center)
        q1.append(lower)
        q3.append(upper)
        eff_middle.append(100 * baseline / center)
        eff_q1.append(100 * baseline / upper)
        eff_q3.append(100 * baseline / lower)
        figure_data.append(dict(nodes=n, ranks=64 * n, variant=variant, runs=4,
                                median_seconds_per_step=center, q1_seconds_per_step=lower,
                                q3_seconds_per_step=upper,
                                median_weak_efficiency_percent=100 * baseline / center,
                                q1_weak_efficiency_percent=100 * baseline / upper,
                                q3_weak_efficiency_percent=100 * baseline / lower))
    time_ax.errorbar(x, middle,
                     yerr=[[m - q for m, q in zip(middle, q1)],
                           [q - m for q, m in zip(q3, middle)]],
                     marker="o", capsize=3, color=colors[variant], label=labels[variant])
    efficiency_ax.errorbar(x, eff_middle,
                           yerr=[[m - q for m, q in zip(eff_middle, eff_q1)],
                                 [q - m for q, m in zip(eff_q3, eff_middle)]],
                           marker="o", capsize=3, color=colors[variant], label=labels[variant])
for ax in (time_ax, efficiency_ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(nodes, [str(n) for n in nodes])
    ax.set_xlabel("SQUID CPU nodes (64 MPI ranks/node)")
    ax.grid(alpha=0.25)
time_ax.set_yscale("log")
time_ax.set_ylabel("Complete timestep wall time (s)")
time_ax.set_title("Median and Q1–Q3")
efficiency_ax.set_ylabel("Weak-scaling efficiency vs 1 node (%)")
efficiency_ax.set_title("Median ratio and Q1–Q3")
efficiency_ax.axhline(100, color="black", linewidth=0.7, alpha=0.5)
time_ax.legend()
fig.suptitle("SQUID 64 ranks/node, one 64³ MeshBlock/rank")
with (out / "series64_median_iqr.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(figure_data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(figure_data)
fig.savefig(out / "series64_scaling.png", dpi=170)
fig.savefig(out / "series64_scaling.pdf")
plt.close(fig)
