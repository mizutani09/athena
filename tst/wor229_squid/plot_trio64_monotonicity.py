#!/usr/bin/env python3
"""Diagnostic median/Q1–Q3 of within-sweep adjacent-size time changes."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
OUT = HERE / "results/aggregate"
with (OUT / "trio64_monotonicity_paired.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 18:
    raise ValueError("expected six adjacent-size comparisons for each of three models")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
for ax, (variant, label, color) in zip(axes, (
        ("hd", "HD", "#1f77b4"), ("mhd", "MHD", "#c65b18"),
        ("mhd_fld", "MHD+FLD", "#2e8b57"))):
    group = [row for row in rows if row["variant"] == variant]
    middle = [float(row["median_percent_step_time_change"]) for row in group]
    lower = [float(row["q1_percent_step_time_change"]) for row in group]
    upper = [float(row["q3_percent_step_time_change"]) for row in group]
    ax.errorbar(range(6), middle, yerr=[[m-q for m, q in zip(middle, lower)],
                                        [q-m for m, q in zip(middle, upper)]],
                color=color, marker="o", capsize=3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(6), [f"{row['left_nodes']}→{row['right_nodes']}" for row in group],
                  rotation=45, ha="right")
    ax.set_title(label)
    ax.set_ylabel("Paired step-time change (%)")
    ax.grid(axis="y", alpha=0.25)
fig.suptitle("SQUID 2026-12-13 submission sweeps: median and Q1–Q3 (15–16 pairs)")
fig.savefig(OUT / "trio64_monotonicity_paired.png", dpi=170)
fig.savefig(OUT / "trio64_monotonicity_paired.pdf")
plt.close(fig)
