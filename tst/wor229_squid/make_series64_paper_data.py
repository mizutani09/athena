#!/usr/bin/env python3
"""Export the fixed-source SQUID 64-rank/node series for the paper figure."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


HERE = Path(__file__).resolve().parent
AGGREGATE = HERE / "results" / "aggregate"
NODES = (1, 2, 4, 8, 16, 32, 64)
VARIANTS = ("hd", "mhd", "mhd_fld")
CELLS_PER_RANK = 64**3


def quartiles(values):
    ordered = sorted(values)
    if len(ordered) != 4:
        raise ValueError(f"expected four independent allocations, got {len(ordered)}")
    q1, _, q3 = quantiles(ordered, n=4, method="inclusive")
    return median(ordered), q1, q3


def main():
    with (AGGREGATE / "series64_rank0_runs.csv").open(newline="") as stream:
        source = list(csv.DictReader(stream))
    groups = defaultdict(list)
    run_rows = []
    for row in source:
        nodes = int(row["nodes"])
        variant = row["variant"]
        ranks = int(row["ranks"])
        steps = int(row["timed_steps"])
        seconds = float(row["wall_seconds_per_step"])
        if (nodes not in NODES or variant not in VARIANTS or
                ranks != 64 * nodes or steps != 90 or seconds <= 0):
            raise ValueError(f"unexpected run metadata: {row['job']}")
        total_cells = CELLS_PER_RANK * ranks
        global_rate = total_cells / seconds / 1e6
        data = dict(
            job=row["job"], nodes=nodes, ranks=ranks, variant=variant,
            timed_steps=steps, total_cells=total_cells,
            seconds_per_step=seconds,
            throughput_mzone_s_global=global_rate,
            throughput_mzone_s_node=global_rate / nodes,
            throughput_mzone_s_rank=global_rate / ranks,
        )
        groups[nodes, variant].append(data)
        run_rows.append(data)
    if len(source) != len(NODES) * len(VARIANTS) * 4:
        raise ValueError(f"expected 84 variant runs, got {len(source)}")
    if len({row["job"] for row in source}) != len(NODES) * 4:
        raise ValueError("expected 28 distinct PBS allocations")

    run_rows.sort(key=lambda row: (row["nodes"], VARIANTS.index(row["variant"]), row["job"]))
    with (AGGREGATE / "series64_paper_runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(run_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(run_rows)

    summary = []
    for nodes in NODES:
        for variant in VARIANTS:
            rows = groups[nodes, variant]
            if len(rows) != 4:
                raise ValueError(f"missing runs: {nodes} {variant}")
            result = dict(nodes=nodes, ranks=64 * nodes, variant=variant,
                          runs=4, total_cells=CELLS_PER_RANK * 64 * nodes)
            for key, prefix in (
                ("seconds_per_step", "seconds_per_step"),
                ("throughput_mzone_s_global", "throughput_mzone_s_global"),
                ("throughput_mzone_s_node", "throughput_mzone_s_node"),
                ("throughput_mzone_s_rank", "throughput_mzone_s_rank"),
            ):
                center, q1, q3 = quartiles([row[key] for row in rows])
                result[f"median_{prefix}"] = center
                result[f"q1_{prefix}"] = q1
                result[f"q3_{prefix}"] = q3
            baseline = quartiles([row["seconds_per_step"] for row in groups[1, variant]])[0]
            result["median_weak_efficiency_percent"] = 100 * baseline / result["median_seconds_per_step"]
            result["q1_weak_efficiency_percent"] = 100 * baseline / result["q3_seconds_per_step"]
            result["q3_weak_efficiency_percent"] = 100 * baseline / result["q1_seconds_per_step"]
            summary.append(result)
    with (AGGREGATE / "series64_paper_median_iqr.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
