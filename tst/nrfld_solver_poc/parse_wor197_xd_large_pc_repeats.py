#!/usr/bin/env python3
"""Validate three repeated XD large-cuboid preconditioner runs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import statistics

import numpy as np

from run_wor199_real_solver_survey import LINEAR, NEWTON
from wor199_restart_compare import final_field, scaled_difference

NATIVE = re.compile(r"\[LINEAR_FGMRES\] iterations=(\d+)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True)
    a = p.parse_args()
    with (a.runs / "logs/large-pc-repeat-status.csv").open(newline="") as file:
        statuses = list(csv.DictReader(file))
    rows = []
    for status in statuses:
        label, repeat = status["label"], status["repeat"]
        folder = a.runs / f"run-large-pc-repeat-{label}-{repeat}"
        report = (a.runs / f"logs/large-pc-repeat-{label}-{repeat}.log").read_text()
        linear = LINEAR.findall(report)
        native_linear = NATIVE.findall(report) if label.startswith("native_") else []
        newton = [x for x in NEWTON.findall(report) if float(x[2]) != 0.0]
        timings = []
        for path in folder.glob("rank_*.time"):
            values = path.read_text().strip().split(",")
            if len(values) == 4:
                timings.append(tuple(map(float, values)))
        success = (status["exit_code"] == "0" and status["cycle_complete"] == "1"
                   and len(newton) == 6 and len(timings) == 8
                   and all(x[0] == "converged" for x in newton)
                   and (label.startswith("native_") or
                        (len(linear) == 6 and all(
                            x[0] == "0" and np.isfinite(float(x[2]))
                            and float(x[2]) <= 1e-8 for x in linear))))
        field_diff = ""
        if success:
            native_dir = a.runs / f"run-large-pc-repeat-native_fgmres_mg-{repeat}"
            native = final_field(native_dir)
            final = final_field(folder)
            topology = (final[0] == native[0] and np.array_equal(final[1], native[1])
                        and np.array_equal(final[2], native[2]))
            if topology:
                field_diff = scaled_difference(native[3], final[3])
                success = field_diff <= 1e-10
            else:
                success = False
        rows.append({
            "case": "adaptive_cuboid_large_6step_2nodes", "ranks": 8,
            "method": label, "repeat": repeat,
            "result": "PASS" if success else "FAIL",
            "reason": "converged" if success else
            "timeout" if status["exit_code"] == "124" else f"exit_{status['exit_code']}",
            "linear_iterations_total": (sum(int(x[1]) for x in linear) if linear else
                                        sum(map(int,native_linear)) if native_linear else ""),
            "max_true_relative_schur_residual": max((float(x[2]) for x in linear), default=""),
            "field_scaled_diff_vs_native": field_diff,
            "lis_solve_seconds_sum": sum(float(x[3]) for x in linear) if linear else "",
            "rank_max_wall_seconds": max((x[0] for x in timings), default=""),
            "rank_max_cpu_seconds": max((x[1]+x[2] for x in timings), default=""),
            "rank_max_rss_mib": max((x[3]/1024 for x in timings), default=""),
        })
        print(label, repeat, rows[-1]["result"], flush=True)
    with a.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for label in dict.fromkeys(row["method"] for row in rows):
        group = [row for row in rows if row["method"] == label]
        passing = [row for row in group if row["result"] == "PASS"]
        item = {"method": label, "repeats": len(group), "pass_count": len(passing)}
        for key in ("linear_iterations_total", "max_true_relative_schur_residual",
                    "field_scaled_diff_vs_native", "lis_solve_seconds_sum",
                    "rank_max_wall_seconds", "rank_max_cpu_seconds", "rank_max_rss_mib"):
            values = [float(row[key]) for row in passing if row[key] != ""]
            item[f"median_{key}"] = statistics.median(values) if values else ""
            item[f"range_{key}"] = f"{min(values):.6g}..{max(values):.6g}" if values else ""
        summary.append(item)
    with a.summary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
