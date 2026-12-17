#!/usr/bin/env python3
"""Show the combined guarded-stencil and Jv effect at five nodes."""
import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("output_prefix", type=Path)
    args = p.parse_args()
    with args.csv.open() as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({"font.family": "serif", "font.size": 11,
                         "axes.linewidth": 1.0, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.5, 3.5), constrained_layout=True)
    for pos, (case, color, marker) in enumerate((("wide", "#2673a8", "o"),
                                                   ("sharp", "#c46a2d", "s"))):
        ratios = []
        for rep in (1, 2, 3):
            pair = {r["mode"]: r for r in rows
                    if r["case"] == case and int(r["repeat"]) == rep}
            ratios.append(float(pair["on"]["fld_critical_s"])
                          / float(pair["off"]["fld_critical_s"]))
        ax.plot([pos - .08, pos, pos + .08], ratios, linestyle="none",
                marker=marker, markersize=6, color=color, alpha=.7)
        ax.plot(pos, median(ratios), linestyle="none", marker="_",
                markeredgewidth=2, markersize=18, color="black")
    ax.axhline(1, color="0.45", linestyle="--", linewidth=1)
    ax.set_xticks((0, 1), ("Wide", "Sharp"))
    ax.set_xlim(-.5, 1.5)
    ax.set_yscale("log")
    ax.set_ylim(.5, 4.0)
    ax.set_yticks((.5, 1, 2, 4))
    ax.set_yticklabels(("0.5", "1", "2", "4"))
    ax.minorticks_off()
    ax.set_ylabel("Guard on / off FLD solve time")
    ax.set_title("5 nodes; post-Schur sweeps = 16", fontsize=11)
    ax.grid(axis="y", alpha=.25)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.output_prefix.with_suffix("." + ext), dpi=220)


if __name__ == "__main__":
    main()
