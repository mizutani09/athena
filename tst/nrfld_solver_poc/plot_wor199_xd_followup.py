#!/usr/bin/env python3
"""Plot native/Lis one-node strong and weak scaling from the XD CSV files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hd", type=Path, required=True)
    parser.add_argument("--mhd", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True)
    for index, (variant, source) in enumerate((("HD", args.hd), ("MHD", args.mhd))):
        rows = load(source)
        for column, scaling in enumerate(("strong", "weak")):
            ax = axes[index, column]
            by_method = {}
            for solver in ("native", "lis"):
                selection = sorted((row for row in rows if row["scaling"] == scaling
                                    and row["solver"] == solver),
                                   key=lambda row: int(row["ranks"]))
                if len(selection) != 3 or not all(row["passed"] == "True"
                                                      for row in selection):
                    raise RuntimeError(f"Incomplete {variant} {scaling} {solver}")
                by_method[solver] = selection
                ax.plot([int(row["ranks"]) for row in selection],
                        [float(row["seconds_per_step"]) for row in selection],
                        "o-", label="native FGMRES+MG" if solver == "native"
                        else "Lis FGMRES+MG", linewidth=2)
            baseline = float(by_method["native"][0]["seconds_per_step"])
            ideal = ([baseline * 8/r for r in (8, 16, 32)] if scaling == "strong"
                     else [baseline]*3)
            ax.plot((8, 16, 32), ideal, "--", color="#7e8a97",
                    label="ideal from native 8 ranks", linewidth=1.4)
            ax.set_title(f"{variant} · {scaling} scaling")
            ax.set_ylabel("measured seconds / step")
            ax.set_xticks((8, 16, 32))
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("MPI ranks on one XD node")
    fig.suptitle("Current-source NR-FLD solver scaling (8 cycles, 2 warmup, one run)")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
