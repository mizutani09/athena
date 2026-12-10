#!/usr/bin/env python3
"""Aggregate every valid 90-step SQUID run and draw a publication-neutral plot."""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_files", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in args.csv_files:
        with path.open(newline="") as stream:
            for source in csv.DictReader(stream):
                run = Path(source["run"])
                job = run.parent.name
                if not job.startswith("weak_n"):
                    continue
                nodes = int(job.split("_")[1][1:])
                variant = run.name.rsplit("_r", 1)[0]
                if source["success"] != "True" or int(source["timed_steps"]) != 90:
                    raise ValueError("incomplete baseline run: " + str(run))
                rows.append({
                    "job": job,
                    "run": str(run),
                    "start_time_local": source.get("start_time_local", ""),
                    "end_time_local": source.get("end_time_local", ""),
                    "nodes": nodes,
                    "ranks": int(source["ranks"]),
                    "variant": variant,
                    "seconds_per_step": float(source["wall_seconds_per_step"]),
                    "fld_solve_seconds_per_step": float(source["fld_solve_seconds"]) / 90,
                    "max_rank_rss_kb": int(source["max_rank_rss_kb"]),
                    "fgmres_calls_including_warmup": int(source["fgmres_calls"]),
                    "fgmres_iterations_including_warmup": int(source["fgmres_iterations_total"]),
                    "max_fgmres_true_relative_residual": source["max_fgmres_true_relative_residual"],
                })
    fields = list(rows[0])
    with (args.output_dir / "weak_repeats.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    allocation_groups = defaultdict(list)
    for row in rows:
        groups[(row["variant"], row["nodes"])].append(row)
        allocation_groups[(row["variant"], row["nodes"], row["job"])].append(row)
    allocation_summary = []
    for (variant, nodes, job), group in sorted(allocation_groups.items()):
        values = [row["seconds_per_step"] for row in group]
        allocation_summary.append({
            "variant": variant,
            "nodes": nodes,
            "job": job,
            "runs": len(values),
            "median_seconds_per_step": statistics.median(values),
            "within_allocation_stdev_seconds_per_step": (
                statistics.stdev(values) if len(values) > 1 else 0
            ),
            "min_seconds_per_step": min(values),
            "max_seconds_per_step": max(values),
        })
    with (args.output_dir / "allocation_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(allocation_summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(allocation_summary)
    summary = []
    for (variant, nodes), group in sorted(groups.items()):
        values = [row["seconds_per_step"] for row in group]
        fld = [row["fld_solve_seconds_per_step"] for row in group]
        base = [row["seconds_per_step"] for row in groups[(variant, 1)]]
        allocation_medians = [item["median_seconds_per_step"] for item in allocation_summary
                              if item["variant"] == variant and item["nodes"] == nodes]
        summary.append({
            "variant": variant,
            "nodes": nodes,
            "runs": len(group),
            "allocations": len(set(row["job"] for row in group)),
            "mean_seconds_per_step": statistics.mean(values),
            "median_seconds_per_step": statistics.median(values),
            "stdev_seconds_per_step": statistics.stdev(values) if len(values) > 1 else 0,
            "min_seconds_per_step": min(values),
            "max_seconds_per_step": max(values),
            "median_fld_solve_seconds_per_step": statistics.median(fld),
            "weak_efficiency_vs_n1": statistics.median(base) / statistics.median(values),
            "allocation_median_spread_percent": (
                100 * (max(allocation_medians) - min(allocation_medians))
                / statistics.median(allocation_medians)
            ),
        })
    with (args.output_dir / "weak_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    for ax, variant in zip(axes, ("hd", "mhd", "mhd_fld")):
        medians = []
        for nodes in (1, 2, 4):
            group = groups.get((variant, nodes), [])
            if not group:
                continue
            jobs = sorted(set(row["job"] for row in group))
            for row in group:
                index = jobs.index(row["job"])
                offset = (-0.05 if index == 0 else 0.05)
                ax.scatter(nodes + offset, row["seconds_per_step"], s=20,
                           color=("#3075a4" if index == 0 else "#e28b35"), alpha=0.75)
            medians.append((nodes, statistics.median(row["seconds_per_step"] for row in group)))
        if medians:
            ax.plot(*zip(*medians), color="black", marker="o", linewidth=1)
        ax.set_title(variant.upper().replace("_", "+"))
        ax.set_xticks((1, 2, 4))
        ax.set_xlabel("SQUID CPU nodes")
        ax.set_ylabel("Complete timestep wall time (s)")
        ax.grid(alpha=0.2)
    axes[0].legend(handles=[
        Line2D([0], [0], marker="o", linestyle="none", color="#3075a4", label="allocation 1"),
        Line2D([0], [0], marker="o", linestyle="none", color="#e28b35", label="allocation 2"),
        Line2D([0], [0], marker="o", color="black", label="median"),
    ], fontsize=7, loc="upper center")
    fig.savefig(args.output_dir / "weak_scaling.png", dpi=200)
    fig.savefig(args.output_dir / "weak_scaling.pdf")


if __name__ == "__main__":
    main()
