#!/usr/bin/env python3
"""Regenerate the matched five-node Jv timing figure from audited CSV."""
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
                         "axes.linewidth": 1.0, "lines.linewidth": 1.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True,
                             constrained_layout=True)
    colors = {"gate": "#2673a8", "face": "#c46a2d"}
    markers = {"gate": "o", "face": "s"}
    for ax, case in zip(axes, ("wide", "sharp")):
        ax.axhline(1.0, color="0.45", linewidth=1, linestyle="--")
        for pos, mode in enumerate(("gate", "face")):
            vals = []
            for rep in (1, 2, 3):
                subset = {r["mode"]: r for r in rows
                          if r["case"] == case and int(r["repeat"]) == rep}
                vals.append(float(subset[mode]["fld_critical_s"])
                            / float(subset["base"]["fld_critical_s"]))
            ax.plot([pos - 0.09, pos, pos + 0.09], vals,
                    linestyle="none", marker=markers[mode], markersize=5,
                    color=colors[mode], alpha=0.75)
            ax.plot(pos, median(vals), marker="_", markersize=17,
                    linestyle="none", markeredgewidth=2, color="black")
        ax.set_xticks((0, 1), ("Gated Jv", "Gated Jv + face-only"))
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(f"{case.capitalize()} Gaussian")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("FLD solve time / current method")
    fig.suptitle("5 nodes; 560 MPI ranks; post-Schur sweeps = 16; three paired runs",
                 fontsize=10)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.output_prefix.with_suffix("." + ext), dpi=220)


if __name__ == "__main__":
    main()
