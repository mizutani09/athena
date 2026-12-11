#!/usr/bin/env python3
"""Aggregate verified all-rank SQUID CSVs copied from the remote stage."""
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median, stdev

here = Path(__file__).resolve().parent
out = here / "results/aggregate"
with (out / "series64_remote_runs.csv").open() as f:
    runs = list(csv.DictReader(f))
with (out / "series64_remote_jobs.csv").open() as f:
    jobs = list(csv.DictReader(f))

if len(jobs) != 28 or len(runs) != 84:
    raise ValueError(f"expected 28 successful full jobs and 84 variant runs; got {len(jobs)}, {len(runs)}")
grouped = defaultdict(list)
for row in runs:
    nodes = int(row["nodes"])
    variant = row["variant"]
    if int(row["ranks"]) != 64 * nodes or int(row["timed_steps"]) != 90 or row["success"] != "True":
        raise ValueError(f"invalid run {row['run']}")
    grouped[nodes, variant].append(row)

summary = []
for (nodes, variant), members in sorted(grouped.items()):
    if len(members) != 4:
        raise ValueError(f"expected four runs at {nodes} {variant}")
    times = [float(row["wall_seconds_per_step"]) for row in members]
    solves = [float(row["fld_solve_seconds"]) / 90 for row in members]
    base = mean(float(row["wall_seconds_per_step"]) for row in grouped[1, variant])
    summary.append(dict(nodes=nodes, ranks=64 * nodes, variant=variant, runs=4,
                        mean_seconds_per_step=mean(times),
                        median_seconds_per_step=median(times),
                        stdev_seconds_per_step=stdev(times),
                        min_seconds_per_step=min(times),
                        max_seconds_per_step=max(times),
                        mean_fld_solve_seconds_per_step=mean(solves),
                        weak_efficiency_vs_n1_mean=base / mean(times),
                        max_rank_rss_kb=max(int(row["max_rank_rss_kb"]) for row in members),
                        max_fgmres_true_relative_residual=max(
                            (float(row["max_fgmres_true_relative_residual"])
                             for row in members if row["max_fgmres_true_relative_residual"]),
                            default="")))

with (out / "series64_summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)

node_hours = 0.0
for job in jobs:
    start = datetime.fromisoformat(job["start_local"].replace(",", "."))
    end = datetime.fromisoformat(job["end_local"].replace(",", "."))
    node_hours += int(job["nodes"]) * (end - start).total_seconds() / 3600
print(f"28 jobs, {node_hours:.4f} measured node-hours")
