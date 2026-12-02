#!/usr/bin/env python3
"""Plot paired XD weak-scaling measurements from aggregate CSV."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [row for row in csv.DictReader(args.aggregate.open())
            if row["config"] == "fgmres_mg_vcycle"]
    if not rows:
        raise SystemExit("No complete replicated measurements")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    styles = {"native": ("#1f77b4", "o"), "lis": ("#d62728", "s")}
    for variant in ("HD", "MHD"):
        for method in ("native", "lis"):
            selected = sorted((row for row in rows if row["variant"] == variant
                               and row["method"] == method),
                              key=lambda row: int(row["nodes"]))
            if not selected:
                continue
            color, marker = styles[method]
            linestyle = "-" if variant == "HD" else "--"
            x = [int(row["nodes"]) for row in selected]
            label = f"{variant} {method}"
            axes[0].plot(x, [float(row["seconds_per_step_median"]) for row in selected],
                         color=color, marker=marker, linestyle=linestyle, label=label)
            if all(row["weak_efficiency_vs_1n"] for row in selected):
                axes[1].plot(x, [100*float(row["weak_efficiency_vs_1n"])
                                 for row in selected], color=color, marker=marker,
                             linestyle=linestyle, label=label)
    axes[0].set(ylabel="Seconds / measured step", xlabel="Nodes (112 MPI ranks/node)")
    axes[1].set(ylabel="Weak-scaling efficiency (%)", xlabel="Nodes (112 MPI ranks/node)")
    axes[1].axhline(100, color="0.65", linewidth=0.8, zorder=0)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(sorted({int(row["nodes"]) for row in rows}))
        ax.set_xticklabels([str(x) for x in sorted({int(row["nodes"]) for row in rows})])
        ax.grid(True, axis="y", color="0.87", linewidth=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
