#!/usr/bin/env python3
"""Plot paired two-repetition XD 112/224-rank weak scaling."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.csv.open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for ax, variant in zip(axes, ("HD", "MHD")):
        for method, color in (("native", "#2874a6"), ("lis", "#c45b3c")):
            subset = sorted((r for r in rows if r["variant"] == variant
                             and r["method"] == method),
                            key=lambda r: int(r["ranks"]))
            if len(subset) != 2 or any(int(r["repetitions"]) != 2 for r in subset):
                raise RuntimeError(f"Incomplete {variant}/{method} paired series")
            rank = [int(r["ranks"]) for r in subset]
            med = [float(r["seconds_per_step_median"]) for r in subset]
            lo = [m-float(r["seconds_per_step_min"])
                  for m, r in zip(med, subset)]
            hi = [float(r["seconds_per_step_max"])-m
                  for m, r in zip(med, subset)]
            ax.errorbar(rank, med, yerr=[lo, hi], marker="o", capsize=5,
                        color=color, linewidth=2, label=method)
        ax.set_title(f"{variant}: 64³ cells per rank")
        ax.set_xticks((112, 224))
        ax.set_xlabel("MPI ranks (1 → 2 nodes)")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0].set_ylabel("seconds / step: median and two-run range")
    fig.suptitle("Current-source NR-FLD weak scaling (8 cycles, 1 warmup)")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
