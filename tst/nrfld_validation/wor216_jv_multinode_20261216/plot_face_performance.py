#!/usr/bin/env python3
"""Plot paired critical-path timing ratios for the isolated face-loop trial."""
import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("two_node_csv", type=Path)
    p.add_argument("five_node_csv", type=Path)
    p.add_argument("output_prefix", type=Path)
    args = p.parse_args()
    data = {2: rows(args.two_node_csv), 5: rows(args.five_node_csv)}
    plt.rcParams.update({"font.family": "serif", "font.size": 11,
                         "axes.linewidth": 1, "lines.linewidth": 1.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.5, 3.5), constrained_layout=True)
    for case, color, marker, offset in (("wide", "#2673a8", "o", -0.08),
                                         ("sharp", "#c46a2d", "s", 0.08)):
        xs, ys = [], []
        for node, table in data.items():
            ratios = []
            for rep in (1, 2, 3):
                pair = {r["mode"]: r for r in table
                        if r["case"] == case and int(r["repeat"]) == rep}
                ratios.append(float(pair["stateface"]["fld_critical_s"])
                              / float(pair["gate"]["fld_critical_s"]))
            ax.plot([node + offset] * 3, ratios, linestyle="none",
                    marker=marker, color=color, markersize=5, alpha=.7)
            xs.append(node + offset)
            ys.append(median(ratios))
        ax.plot(xs, ys, marker=marker, color=color, label=case.capitalize())
    ax.axhline(1, color="0.5", linewidth=1, linestyle="--")
    ax.set_xticks((2, 5), ("2 nodes\n224 ranks", "5 nodes\n560 ranks"))
    ax.set_xlim(1.5, 5.5)
    ax.set_ylim(0.55, 1.05)
    ax.set_ylabel("Face-only / gated Jv FLD solve time")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    ax.set_title("Three paired runs; 5 warm-up + 55 measured steps", fontsize=11)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.output_prefix.with_suffix("." + ext), dpi=220)


if __name__ == "__main__":
    main()
