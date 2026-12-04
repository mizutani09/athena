#!/usr/bin/env python3
"""Compare two-node Lis survey logs and final fields with the native result."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from run_wor199_real_solver_survey import LINEAR, NEWTON
from wor199_restart_compare import final_field, scaled_difference


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--survey", type=Path, required=True)
    p.add_argument("--native-reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    reference = final_field(a.native_reference)
    with (a.survey / "logs/cuboid-survey-status.csv").open(newline="") as file:
        statuses = list(csv.DictReader(file))
    rows = []
    for status in statuses:
        method, pc = status["method"], status["preconditioner"]
        name = f"{method}_{pc}"
        report = (a.survey / f"logs/cuboid-survey-{name}.log").read_text()
        linear = LINEAR.findall(report)
        newton = [x for x in NEWTON.findall(report) if float(x[2]) != 0.0]
        codes = [int(x[0]) for x in linear]
        completed = status["exit_code"] == "0" and status["cycle_complete"] == "1"
        success = (completed and len(newton) == 6 and len(linear) == 6
                   and all(x[0] == "converged" for x in newton)
                   and all(x == 0 for x in codes)
                   and all(np.isfinite(float(x[2])) and float(x[2]) <= 1e-8 for x in linear))
        field_diff = ""
        if success:
            final = final_field(a.survey / f"run-cuboid-survey-{name}")
            topology = (final[0] == reference[0]
                        and np.array_equal(final[1], reference[1])
                        and np.array_equal(final[2], reference[2]))
            field_diff = scaled_difference(reference[3], final[3]) if topology else float("nan")
            success = topology and field_diff <= 1e-10
        reason = ("converged" if success else
                  f"lis_status_{next((x for x in codes if x != 0), 'unknown')}"
                  if any(x != 0 for x in codes) else
                  f"exit_{status['exit_code']}")
        rows.append({
            "case": "adaptive_cuboid_6step_2nodes", "ranks": 8, "nodes": 2,
            "method": method, "preconditioner": pc,
            "result": "PASS" if success else "FAIL", "reason": reason,
            "exit_code": status["exit_code"], "linear_solves": len(linear),
            "linear_iterations": ";".join(x[1] for x in linear),
            "max_true_relative_schur_residual": max((float(x[2]) for x in linear), default=""),
            "lis_solve_seconds_sum": sum(float(x[3]) for x in linear),
            "peak_rank_rss_mib": max((float(x[4]) for x in linear), default=""),
            "field_scaled_diff_vs_native": field_diff,
        })
        print(name, rows[-1]["result"], reason)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    assert len(rows) == 23 and sum(x["result"] == "PASS" for x in rows) == 20


if __name__ == "__main__":
    main()
