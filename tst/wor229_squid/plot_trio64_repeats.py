#!/usr/bin/env python3
"""Plot fixed-source SQUID trio medians with inclusive Q1–Q3 whiskers."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
OUT = HERE / "results/aggregate"
with (OUT / "trio64_combined_median_iqr.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 21:
    raise ValueError("expected 21 configurations")
nodes = (1, 2, 4, 8, 16, 32, 64)
series = (
    ("hd", "HD", "#1f77b4"),
    ("mhd", "MHD", "#c65b18"),
    ("mhd_fld", "MHD+FLD", "#2e8b57"),
)


def measure(group, field):
    center = [float(group[n][f"median_{field}"]) for n in nodes]
    q1 = [float(group[n][f"q1_{field}"]) for n in nodes]
    q3 = [float(group[n][f"q3_{field}"]) for n in nodes]
    return center, [[c - a for c, a in zip(center, q1)],
                    [b - c for c, b in zip(center, q3)]]


fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
fields = (
    ("seconds_per_step", "Complete timestep wall time (s)"),
    ("throughput_mzone_s_rank", "Throughput (MZone/s/rank)"),
    ("weak_efficiency_percent", "Weak-scaling efficiency (%)"),
)
for variant, label, color in series:
    group = {int(row["nodes"]): row for row in rows if row["variant"] == variant}
    if set(group) != set(nodes):
        raise ValueError(f"missing node count for {variant}")
    for ax, (field, _) in zip(axes, fields):
        middle, error = measure(group, field)
        ax.errorbar(nodes, middle, yerr=error, marker="o", capsize=3,
                    color=color, label=label)
for ax, (_, ylabel) in zip(axes, fields):
    ax.set_xscale("log", base=2)
    ax.set_xticks(nodes, [str(n) for n in nodes])
    ax.set_xlabel("SQUID CPU nodes (64 ranks/node)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
axes[0].set_yscale("log")
axes[1].set_yscale("log")
axes[2].axhline(100, color="black", linewidth=0.7, alpha=0.5)
axes[0].legend()
counts = [int(row["runs"]) for row in rows]
count_label = str(counts[0]) if len(set(counts)) == 1 else f"{min(counts)}–{max(counts)}"
fig.suptitle(f"SQUID fixed-source weak scaling, {count_label} sets per size: median and Q1–Q3")
fig.savefig(OUT / "trio64_combined_median_iqr.png", dpi=170)
fig.savefig(OUT / "trio64_combined_median_iqr.pdf")
plt.close(fig)
