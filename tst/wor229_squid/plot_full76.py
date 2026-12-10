#!/usr/bin/env python3
"""Plot mean and median complete-step weak scaling for the SQUID series."""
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
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), layout="constrained")
    mean_time, mean_efficiency = axes[0]
    median_time, median_efficiency = axes[1]
    for variant in labels:
        present = [node for node in nodes if (node, variant) in data]
        times = [float(data[(node, variant)]["mean_seconds_per_step"]) for node in present]
        medians = [float(data[(node, variant)]["median_seconds_per_step"])
                   for node in present]
        lower = [value - float(data[(node, variant)]["min_seconds_per_step"])
                 for node, value in zip(present, times)]
        upper = [float(data[(node, variant)]["max_seconds_per_step"]) - value
                 for node, value in zip(present, times)]
        base = float(data[(1, variant)]["mean_seconds_per_step"])
        median_base = float(data[(1, variant)]["median_seconds_per_step"])
        efficiency = [base / value for value in times]
        median_ratios = [median_base / value for value in medians]
        mean_time.errorbar(present, times, yerr=[lower, upper], marker="o", capsize=3,
                           color=colors[variant], label=labels[variant])
        mean_efficiency.plot(present, [100 * value for value in efficiency], marker="o",
                             color=colors[variant], label=labels[variant])
        median_time.plot(present, medians, marker="o", color=colors[variant],
                         label=labels[variant])
        median_efficiency.plot(present, [100 * value for value in median_ratios],
                               marker="o", color=colors[variant], label=labels[variant])
        for node, value, median_value, ratio, median_ratio in zip(
                present, times, medians, efficiency, median_ratios):
            rows.append({"variant": variant, "nodes": node, "ranks": 76 * node,
                         "runs": data[(node, variant)]["runs"],
                         "mean_seconds_per_step": value,
                         "median_seconds_per_step": median_value,
                         "weak_efficiency_mean": ratio,
                         "weak_efficiency_median": median_ratio})
    for axis in axes.flat:
        axis.set_xscale("log", base=2)
        axis.set_xticks(nodes, [str(node) for node in nodes])
        axis.set_xlabel("Nodes (76 MPI ranks/node)")
        axis.grid(True, alpha=0.25)
    for axis in (mean_time, median_time):
        axis.set_yscale("log")
        axis.set_ylabel("Complete timestep wall time (s)")
    mean_time.set_ylim(0.1, 20)
    median_time.set_ylim(0.1, 3.2)
    for axis in (mean_efficiency, median_efficiency):
        axis.set_ylabel("Weak scaling efficiency vs 1 node (%)")
    mean_efficiency.set_ylim(0, 110)
    median_efficiency.set_ylim(90, 110)
    mean_time.set_title("Arithmetic mean and full range")
    mean_efficiency.set_title("Efficiency from means")
    median_time.set_title("Median")
    median_efficiency.set_title("Efficiency from medians")
    mean_time.legend(loc="best")
    fig.suptitle("SQUID full-core weak scaling, four allocations/size, 64³ cells/rank")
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
