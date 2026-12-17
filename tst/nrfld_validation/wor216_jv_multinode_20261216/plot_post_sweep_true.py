#!/usr/bin/env python3
"""Plot true Schur residual after post-FGMRES smoothing for guard on/off."""
import argparse
import csv
from pathlib import Path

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
    fig, ax = plt.subplots(figsize=(5.5, 3.5), constrained_layout=True)
    styles = {"off": ("#2673a8", "o", "Guard off"),
              "on": ("#c46a2d", "s", "Guard on")}
    for mode, (color, marker, label) in styles.items():
        subset = sorted((r for r in rows if r["mode"] == mode),
                        key=lambda r: int(r["post_schur_smooth"]))
        x = [int(r["post_schur_smooth"]) for r in subset]
        y = [float(r["after_rel"]) for r in subset]
        before = float(subset[0]["before_rel"])
        ax.plot(x, y, marker=marker, color=color, label=label)
        ax.axhline(before, color=color, alpha=0.55, linestyle="--", linewidth=1)
    ax.set_yscale("log")
    ax.set_xticks((0, 1, 2, 4, 8, 16))
    ax.set_xlabel("Post-FGMRES Jacobi sweeps")
    ax.set_ylabel("True relative Schur residual after sweeps")
    ax.grid(alpha=0.23, which="both")
    ax.legend(frameon=False)
    fig.suptitle("32 MPI ranks; one timestep; dashed: before sweeps", fontsize=10)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.output_prefix.with_suffix("." + ext), dpi=220)


if __name__ == "__main__":
    main()
