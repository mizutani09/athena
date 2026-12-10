#!/usr/bin/env python3
"""Plot within-machine weak efficiencies without conflating ranks per node."""
import argparse
import csv
from pathlib import Path


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--squid-summary", required=True, type=Path)
    parser.add_argument("--xd-reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    squid = read_rows(args.squid_summary)
    xd = read_rows(args.xd_reference)
    configurations = []
    for variant in ("hd", "mhd", "mhd_fld"):
        for machine, source, node_key, rank_key, seconds_key in (
            ("SQUID", squid, "nodes", None, "median_seconds_per_step"),
            ("XD2000", xd, "active_nodes", "mpi_ranks", "seconds_per_step_median"),
        ):
            first = next(row for row in source
                         if row["variant"] == variant and int(row[node_key]) == 1)
            ranks = 64 if machine == "SQUID" else int(first[rank_key])
            seconds = float(first[seconds_key])
            configurations.append({
                "machine": machine,
                "variant": variant,
                "ranks_per_node": ranks,
                "cells_per_rank": 64 ** 3,
                "cells_per_node": ranks * 64 ** 3,
                "median_seconds_per_step": seconds,
                "zone_updates_per_second_per_rank": (64 ** 3) / seconds,
                "zone_updates_per_second_per_node": ranks * (64 ** 3) / seconds,
                "comparison_note": "different ranks and total cells per node",
            })
    with (args.output_dir / "platform_configurations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(configurations[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(configurations)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    for ax, variant in zip(axes, ("hd", "mhd", "mhd_fld")):
        s = sorted((row for row in squid if row["variant"] == variant),
                   key=lambda row: int(row["nodes"]))
        x = sorted((row for row in xd if row["variant"] == variant),
                   key=lambda row: int(row["active_nodes"]))
        ax.plot([int(row["nodes"]) for row in s],
                [float(row["weak_efficiency_vs_n1"]) for row in s],
                marker="o", color="#3075a4", label="SQUID, 64 ranks/node")
        ax.plot([int(row["active_nodes"]) for row in x],
                [float(row["weak_scaling_efficiency"]) for row in x],
                marker="s", color="#e28b35", label="XD2000, 112 ranks/node")
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.8, 25)
        ax.set_xticks((1, 2, 4, 5, 10, 20))
        ax.set_xticklabels(("1", "2", "4", "5", "10", "20"))
        ax.set_ylim(0.88, 1.02)
        ax.set_title(variant.upper().replace("_", "+"))
        ax.set_xlabel("Nodes")
        ax.set_ylabel("Within-machine weak efficiency")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.savefig(args.output_dir / "within_machine_efficiency.png", dpi=200)
    fig.savefig(args.output_dir / "within_machine_efficiency.pdf")


if __name__ == "__main__":
    main()
