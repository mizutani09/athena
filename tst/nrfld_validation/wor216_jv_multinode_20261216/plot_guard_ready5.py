#!/usr/bin/env python3
"""Plot paired five-node FLD timing for the guarded integration candidate."""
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
        rows = [r for r in csv.DictReader(f) if r["cohort"] == "guard_ready5"]
    plt.rcParams.update({"font.family": "serif", "font.size": 11,
                         "axes.linewidth": 1.0, "lines.linewidth": 1.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.4, 3.6), constrained_layout=True)
    colors = {"wide": "#2673a8", "sharp": "#c46a2d"}
    for x, case in enumerate(("wide", "sharp")):
        ratios = []
        for rep in (1, 2, 3):
            pair = {r["mode"]: r for r in rows if r["case"] == case
                    and int(r["repeat"]) == rep}
            ratios.append(float(pair["on"]["fld_critical_s"])
                          / float(pair["off"]["fld_critical_s"]))
        ax.scatter([x - 0.10, x, x + 0.10], ratios,
                   color=colors[case], s=35, zorder=3)
        ax.plot([x - 0.22, x + 0.22], [median(ratios)] * 2,
                color="black", linewidth=2, zorder=4)
    ax.axhline(1, color="0.5", linestyle="--", linewidth=1)
    ax.set_xticks((0, 1), ("Wide Gaussian", "Sharp Gaussian"))
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel("FLD solve time: guard on / guard off")
    ax.set_ylim(0, 2.7)
    ax.grid(axis="y", alpha=0.2)
    fig.suptitle("5 nodes; 560 ranks; 55 measured steps; 3 paired runs\n"
                 "Guard off: post=16; guard on: post=0", fontsize=10)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.output_prefix.with_suffix("." + ext), dpi=220)


if __name__ == "__main__":
    main()
