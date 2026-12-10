#!/usr/bin/env python3
"""Plot mean complete-step weak scaling for the 76-rank/node SQUID series."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    parser.add_argument("--summary", type=Path,
                        default=here / "results/aggregate/full76_summary.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=here / "results/aggregate")
    args = parser.parse_args()
    summary = list(csv.DictReader(args.summary.open()))
    data = {(int(row["nodes"]), row["variant"]): row for row in summary}
    nodes = sorted({key[0] for key in data})
    labels = {"hd": "HD", "mhd": "MHD", "mhd_fld": "MHD+FLD"}
    colors = {"hd": "#1f77b4", "mhd": "#d2691e", "mhd_fld": "#2e8b57"}
    rows = []
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    for variant in labels:
        present = [node for node in nodes if (node, variant) in data]
        times = [float(data[(node, variant)]["mean_seconds_per_step"]) for node in present]
        deviations = [float(data[(node, variant)]["stdev_seconds_per_step"] or 0)
                      for node in present]
        base = float(data[(1, variant)]["mean_seconds_per_step"])
        efficiency = [base / value for value in times]
        left.errorbar(present, times, yerr=deviations, marker="o", capsize=3,
                      color=colors[variant], label=labels[variant])
        right.plot(present, [100 * value for value in efficiency], marker="o",
                   color=colors[variant], label=labels[variant])
        for node, value, ratio in zip(present, times, efficiency):
            rows.append({"variant": variant, "nodes": node, "ranks": 76 * node,
                         "runs": data[(node, variant)]["runs"],
                         "mean_seconds_per_step": value, "weak_efficiency": ratio})
    for axis in (left, right):
        axis.set_xscale("log", base=2)
        axis.set_xticks(nodes, [str(node) for node in nodes])
        axis.set_xlabel("Nodes (76 MPI ranks/node)")
        axis.grid(True, alpha=0.25)
    left.set_yscale("log")
    left.set_yticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    left.set_ylim(0.11, 3.1)
    left.set_ylabel("Complete timestep wall time (s)")
    right.set_ylabel("Weak scaling efficiency vs 1 node (%)")
    right.set_ylim(90, 102)
    left.legend(loc="best")
    fig.suptitle("SQUID full-core weak scaling, mean per size, 64³ cells/rank")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "full76_scaling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig.savefig(args.output_dir / "full76_scaling.png", dpi=170)
    fig.savefig(args.output_dir / "full76_scaling.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
