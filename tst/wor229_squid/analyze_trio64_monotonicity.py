#!/usr/bin/env python3
"""Exploratory, fully enumerated monotonicity checks for the 20-set SQUID data.

All filters and paired comparisons below are reported, including those that do
not give monotone medians. No observations are removed from the primary data.
"""

import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median, quantiles
import tarfile

import numpy as np


HERE = Path(__file__).resolve().parent
AGG = HERE / "results/aggregate"
NODES = (1, 2, 4, 8, 16, 32, 64)
VARIANTS = ("hd", "mhd", "mhd_fld")


def read(name):
    with (AGG / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (AGG / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def quartiles(values):
    q1, _, q3 = quantiles(sorted(values), n=4, method="inclusive")
    return median(values), q1, q3


def isotonic_non_decreasing(values, weights):
    """Pool adjacent violators with weights; this fits medians, not raw runs."""
    blocks = []
    for index, (value, weight) in enumerate(zip(values, weights)):
        blocks.append([index, index, value * weight, weight])
        while len(blocks) >= 2 and blocks[-2][2] / blocks[-2][3] > blocks[-1][2] / blocks[-1][3]:
            right = blocks.pop()
            left = blocks[-1]
            left[1] = right[1]
            left[2] += right[2]
            left[3] += right[3]
    fitted = [0.0] * len(values)
    for first, last, total, weight in blocks:
        for index in range(first, last + 1):
            fitted[index] = total / weight
    return fitted


def main():
    runs = read("trio64_combined_runs.csv")
    jobs = [*read("series64_jobs.csv"), *read("trio64_jobs.csv"),
            *read("trio64_failures.csv")]
    starts = {row["job"]: datetime.fromisoformat(row["start_local"].replace(",", "."))
              for row in jobs}
    if len(runs) != 420 or len(starts) != len(jobs):
        raise ValueError("expected 420 complete variant runs and unique job starts")
    for row in runs:
        row["nodes"] = int(row["nodes"])
        row["sweep"] = int(row["sweep"])
        row["seconds"] = float(row["seconds_per_step"])
        row["allocation_start"] = starts[row["job"]]
        root = row["job"]
        prefix, job_id = root.split("_0:")
        archive = HERE / "results/raw" / f"{prefix}_{job_id.split('.')[0]}_receipt.tar.gz"
        with tarfile.open(archive, "r:gz") as tar:
            member = tar.extractfile(f"{root}/{row['variant']}/start.txt")
            if member is None:
                raise ValueError(f"missing variant start in {archive}")
            row["start"] = datetime.fromisoformat(member.read().decode().strip().replace(",", "."))

    # These partitions have clear calendar or scheduling meanings. List every
    # partition, and never use a successful one as a replacement for all data.
    groups = (
        ("all_complete", lambda r: True, NODES),
        ("dec11_only", lambda r: r["start"].day == 11, NODES),
        ("dec13_only", lambda r: r["start"].day == 13, NODES),
        ("dec13_before_1230", lambda r: r["start"].day == 13 and
         r["start"].hour == 12 and r["start"].minute < 30, NODES),
        ("dec13_1230_to_1300", lambda r: r["start"].day == 13 and
         r["start"].hour == 12 and r["start"].minute >= 30, NODES),
        ("dec13_sweeps_1_to_8", lambda r: r["period"] == "repeat_20261213" and
         1 <= r["sweep"] <= 8, NODES),
        ("dec13_sweeps_9_to_16", lambda r: r["period"] == "repeat_20261213" and
         9 <= r["sweep"] <= 16, NODES),
        ("all_factor4_nodes", lambda r: True, (1, 4, 16, 64)),
    )
    subset_rows = []
    for name, predicate, node_list in groups:
        for variant in VARIANTS:
            medians = []
            group_rows = []
            for nodes in node_list:
                values = [r["seconds"] for r in runs if r["variant"] == variant and
                          r["nodes"] == nodes and predicate(r)]
                if not values:
                    raise ValueError(f"empty subset: {name} {variant} {nodes}")
                middle, q1, q3 = quartiles(values)
                medians.append(middle)
                group_rows.append(dict(subset=name, variant=variant, nodes=nodes,
                                       runs=len(values), median_seconds_per_step=middle,
                                       q1_seconds_per_step=q1, q3_seconds_per_step=q3))
            monotone = all(left <= right for left, right in zip(medians, medians[1:]))
            for row in group_rows:
                row["nondecreasing_time_medians"] = monotone
            subset_rows.extend(group_rows)
    write("trio64_monotonicity_subsets.csv", subset_rows)

    # Sweep IDs were assigned before job results; adjacent-size jobs in a sweep
    # are separate allocations, so matching controls time only approximately.
    by_sweep = {(r["sweep"], r["nodes"], r["variant"]): r for r in runs
                if r["period"] == "repeat_20261213" and 1 <= r["sweep"] <= 16}
    paired_rows = []
    for variant in VARIANTS:
        for left, right in zip(NODES, NODES[1:]):
            ratios = []
            offsets = []
            for sweep in range(1, 17):
                a = by_sweep.get((sweep, left, variant))
                b = by_sweep.get((sweep, right, variant))
                if a is None or b is None:
                    continue
                ratios.append(100 * (b["seconds"] / a["seconds"] - 1))
                offsets.append(abs((b["allocation_start"] - a["allocation_start"]).total_seconds()) / 60)
            middle, q1, q3 = quartiles(ratios)
            paired_rows.append(dict(variant=variant, left_nodes=left, right_nodes=right,
                                    paired_sweeps=len(ratios), positive_pairs=sum(v > 0 for v in ratios),
                                    median_percent_step_time_change=middle,
                                    q1_percent_step_time_change=q1,
                                    q3_percent_step_time_change=q3,
                                    median_start_offset_minutes=median(offsets),
                                    max_start_offset_minutes=max(offsets)))
    write("trio64_monotonicity_paired.csv", paired_rows)

    # Fixed-seed bootstrap quantifies the tiny 2-to-4 MHD reversal. It is a
    # sensitivity interval, not a proof of strict monotonicity.
    mhd = [r for r in runs if r["variant"] == "mhd"]
    a = np.array([r["seconds"] for r in mhd if r["nodes"] == 2])
    b = np.array([r["seconds"] for r in mhd if r["nodes"] == 4])
    rng = np.random.default_rng(20261214)
    draws = 50000
    unpaired = np.median(b[rng.integers(len(b), size=(draws, len(b)))], axis=1) - \
               np.median(a[rng.integers(len(a), size=(draws, len(a)))], axis=1)
    ratios = []
    for sweep in range(1, 17):
        left = by_sweep[(sweep, 2, "mhd")]["seconds"]
        right = by_sweep[(sweep, 4, "mhd")]["seconds"]
        ratios.append(100 * (right / left - 1))
    ratios = np.array(ratios)
    paired = np.median(ratios[rng.integers(len(ratios), size=(draws, len(ratios)))], axis=1)
    uncertainty = [
        dict(estimand="pooled_unpaired_median_time_difference_4_minus_2_ms", n=20,
             estimate=1000 * (median(b) - median(a)),
             bootstrap_95_low=1000 * np.quantile(unpaired, .025),
             bootstrap_95_high=1000 * np.quantile(unpaired, .975),
             bootstrap_draws=draws, seed=20261214),
        dict(estimand="dec13_sweep_paired_median_time_ratio_4_over_2_percent", n=16,
             estimate=median(ratios), bootstrap_95_low=np.quantile(paired, .025),
             bootstrap_95_high=np.quantile(paired, .975),
             bootstrap_draws=draws, seed=20261214),
    ]
    write("trio64_monotonicity_uncertainty.csv", uncertainty)

    fitted_rows = []
    for variant in VARIANTS:
        medians = [median(r["seconds"] for r in runs if r["variant"] == variant and
                          r["nodes"] == nodes) for nodes in NODES]
        fitted = isotonic_non_decreasing(medians, [20] * len(NODES))
        for nodes, observed, fit in zip(NODES, medians, fitted):
            fitted_rows.append(dict(variant=variant, nodes=nodes, runs=20,
                                    observed_median_seconds_per_step=observed,
                                    isotonic_fitted_seconds_per_step=fit))
    write("trio64_monotonicity_isotonic.csv", fitted_rows)
    print("wrote all subset screens, paired changes, bootstrap sensitivity and isotonic fit")


if __name__ == "__main__":
    main()
