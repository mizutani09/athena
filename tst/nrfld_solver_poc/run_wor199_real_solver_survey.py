#!/usr/bin/env python3
"""Isolated 2-rank NR-FLD Lis method survey; retain failures in one CSV."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import re
import signal
import subprocess
import time

import numpy as np

from wor199_restart_compare import final_field, scaled_difference

METHODS = ("gmres", "fgmres", "bicgstab", "cgs", "bicgstabl", "gpbicg",
           "tfqmr", "bicgsafe", "idr1", "idrs", "orthomin")
LINEAR = re.compile(r"\[LINEAR_LIS_USER\].*?status=(\d+).*?iterations=(\d+).*?"
                    r"true_relative_residual=(\S+).*?seconds=(\S+).*?"
                    r"peak_rss_mib=(\S+)")
NEWTON = re.compile(r"\[NR\] status=(\S+).*?final_l2=(\S+).*?dt=(\S+)")


def run(cmd: list[str], log: Path, timeout: int) -> tuple[int, float, bool]:
    start = time.perf_counter()
    with log.open("w") as stream:
        process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                   env=os.environ.copy(), start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
            timed_out = True
    return code, time.perf_counter()-start, timed_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--native-reference", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--problem", default="coupled_closed_box_2step")
    parser.add_argument("--meshblocks", type=int, default=2)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--extra-arg", action="append", default=[],
                        help="Athena++ runtime override; repeat as needed")
    parser.add_argument("--timeout", type=int, default=20)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    reference = final_field(args.native_reference)
    rows: list[dict[str, str]] = []
    cases = [(method, preconditioner) for method in METHODS
             for preconditioner in ("none", "jacobi")]
    cases.append(("fgmres", "mg_vcycle"))
    for method, preconditioner in cases:
        name = f"{method}_{preconditioner}"
        folder = args.work / name
        folder.mkdir(exist_ok=True)
        log = args.work / f"{name}.log"
        cmd = ["mpirun", "-np", str(args.ranks), str(args.binary.resolve()),
               "-i", str(args.input.resolve()), "-d", str(folder),
               "nrfld/linear_solver=lis_user", f"nrfld/lis_method={method}",
               f"nrfld/lis_preconditioner={preconditioner}", *args.extra_arg]
        code, wall, timed_out = run(cmd, log, args.timeout)
        text = log.read_text()
        linear = LINEAR.findall(text)
        newton = [match for match in NEWTON.findall(text)
                  if float(match[2]) != 0.0]
        completed = code == 0 and "Terminating on cycle limit" in text
        all_converged = newton and all(item[0] == "converged" for item in newton)
        statuses = [int(item[0]) for item in linear]
        success = (completed and all_converged and linear
                   and all(x == 0 for x in statuses)
                   and all(float(item[2]) <= 1e-8 for item in linear))
        field_diff = ""
        if success:
            try:
                final = final_field(folder)
                if (final[0] != reference[0]
                    or not np.array_equal(final[1], reference[1])
                    or not np.array_equal(final[2], reference[2])):
                    raise AssertionError("final time or mesh topology mismatch")
                field_diff = f"{scaled_difference(reference[3], final[3]):.17e}"
            except Exception as exc:
                success = False
                field_diff = f"field_error:{type(exc).__name__}"
        if success and float(field_diff) > 1e-10:
            success = False
        reason = "converged" if success else (
            "timeout" if timed_out else
            "true_residual_above_gate" if linear and any(
                float(item[2]) > 1e-8 for item in linear) else
            f"lis_status_{next((x for x in statuses if x != 0), 'unknown')}"
            if any(x != 0 for x in statuses) else
            next((item[0] for item in newton if item[0] != "converged"),
                 f"process_exit_{code}"))
        row = {
            "problem": args.problem, "ranks": str(args.ranks),
            "meshblocks": str(args.meshblocks),
            "method": method, "preconditioner": preconditioner,
            "result": "PASS" if success else "FAIL", "reason": reason,
            "process_exit_code": str(code), "newton_solves": str(len(newton)),
            "final_newton_l2": newton[-1][1] if newton else "",
            "linear_solves": str(len(linear)),
            "linear_iterations": ";".join(item[1] for item in linear),
            "max_true_relative_schur_residual": (
                f"{max(float(item[2]) for item in linear):.17e}" if linear else ""),
            "lis_solve_seconds_sum": (
                f"{sum(float(item[3]) for item in linear):.17e}" if linear else ""),
            "peak_rank_rss_mib": (
                f"{max(float(item[4]) for item in linear):.17e}" if linear else ""),
            "field_scaled_diff_vs_native": field_diff,
            "process_wall_seconds": f"{wall:.6f}",
        }
        rows.append(row)
        print(f"{name}: {row['result']} ({reason}), linear={row['linear_iterations']}")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output} ({len(rows)} cases)")


if __name__ == "__main__":
    main()
