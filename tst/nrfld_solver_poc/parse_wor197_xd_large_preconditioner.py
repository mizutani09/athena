#!/usr/bin/env python3
"""Check two-node large-cuboid preconditioner logs against native fields."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

import numpy as np

from run_wor199_real_solver_survey import LINEAR, NEWTON
from wor199_restart_compare import final_field, scaled_difference

NATIVE = re.compile(r"\[LINEAR_FGMRES\] iterations=(\d+)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with (a.runs / "logs/large-pc-status.csv").open(newline="") as file:
        statuses = list(csv.DictReader(file))
    corrected = a.runs / "logs/large-pc-mg_rb_2vc_corrected.log"
    if corrected.exists():
        statuses.append({"label": "mg_rb_2vc_corrected", "exit_code": "0",
                         "cycle_complete": "1" if "Terminating on cycle limit" in corrected.read_text() else "0",
                         "rank_times": "8"})
    native = final_field(a.runs / "run-large-pc-native_fgmres_mg")
    rows = []
    for status in statuses:
        label = status["label"]
        folder = a.runs / f"run-large-pc-{label}"
        report = (a.runs / f"logs/large-pc-{label}.log").read_text()
        linear = LINEAR.findall(report)
        native_linear = NATIVE.findall(report) if label.startswith("native_") else []
        newton = [x for x in NEWTON.findall(report) if float(x[2]) != 0.0]
        times = []
        for path in folder.glob("rank_*.time"):
            fields = path.read_text().strip().split(",")
            if len(fields) == 4:
                times.append(tuple(map(float, fields)))
        success = (status["exit_code"] == "0" and status["cycle_complete"] == "1"
                   and len(newton) == 6 and len(times) == 8
                   and all(x[0] == "converged" for x in newton)
                   and (label.startswith("native_") or
                        (len(linear) == 6 and all(
                            x[0] == "0" and np.isfinite(float(x[2]))
                            and float(x[2]) <= 1e-8 for x in linear))))
        field_diff = ""
        if success:
            final = final_field(folder)
            topology = (final[0] == native[0] and np.array_equal(final[1], native[1])
                        and np.array_equal(final[2], native[2]))
            if topology:
                field_diff = scaled_difference(native[3], final[3])
                success = field_diff <= 1e-10
            else:
                success = False
        rows.append({
            "case": "adaptive_cuboid_large_6step_2nodes", "ranks": 8, "nodes": 2,
            "method": label, "result": "PASS" if success else "FAIL",
            "reason": "converged" if success else
            "timeout" if status["exit_code"] == "124" else
            "configuration_error" if "FATAL ERROR" in report else
            "lis_status_" + next((x[0] for x in linear if x[0] != "0"), "unknown")
            if linear else f"exit_{status['exit_code']}",
            "process_exit_code": status["exit_code"],
            "newton_solves": len(newton), "linear_solves": len(linear),
            "linear_iterations": (";".join(x[1] for x in linear) if linear else
                                  ";".join(native_linear)),
            "max_true_relative_schur_residual": max((float(x[2]) for x in linear), default=""),
            "field_scaled_diff_vs_native": field_diff,
            "lis_solve_seconds_sum": sum(float(x[3]) for x in linear) if linear else "",
            "rank_max_wall_seconds": max((x[0] for x in times), default=""),
            "rank_max_cpu_seconds": max((x[1]+x[2] for x in times), default=""),
            "rank_max_rss_mib": max((x[3]/1024 for x in times), default=""),
        })
        print(label, rows[-1]["result"], rows[-1]["reason"], flush=True)
    with a.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
