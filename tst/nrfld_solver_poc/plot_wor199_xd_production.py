#!/usr/bin/env python3
"""Plot paired production-restart strong-scaling measurements."""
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
    rows = list(csv.DictReader(args.aggregate.open()))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    styles = {"native": ("#1f77b4", "o"), "lis": ("#d62728", "s")}
    for ax, (workload, title) in zip(
            axes, (("collapse", "Mature collapse, conservative AMR"),
                   ("convection", "Convection, legacy operator"))):
        for method in ("native", "lis"):
            selected = sorted(
                (r for r in rows if r["workload"] == workload
                 and r["method"] == method and int(r["ranks"]) == 112 * int(r["nodes"])),
                key=lambda r: int(r["nodes"]))
            if len(selected) != 2 or [int(r["nodes"]) for r in selected] != [1, 5]:
                raise SystemExit(f"Need 1/5-node matched-density data for {workload} {method}")
            color, marker = styles[method]
            times = [float(r["seconds_per_step_median"]) for r in selected]
            ax.plot([1, 5], times, color=color, marker=marker, linewidth=2,
                    label=f"{method} FGMRES + MG")
            ax.plot([1, 5], [times[0], times[0] / 5], color=color,
                    linestyle=":", linewidth=1, alpha=0.6)
        ax.set(xlabel="Nodes (112 MPI ranks/node)", title=title,
               ylabel="Seconds / measured step")
        ax.set_xticks([1, 5])
        ax.grid(True, axis="y", color="0.87", linewidth=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
