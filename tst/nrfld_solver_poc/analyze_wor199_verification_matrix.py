#!/usr/bin/env python3
"""Summarize isolated 2-rank NR-FLD verification runs against native FGMRES."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

import h5py

from wor199_restart_compare import final_field, scaled_difference


def setting(case: str, method: str, root: Path) -> Path:
    if case == "amr_c3":
        return root / f"wor199-amr-ten-{'lis' if method == 'fgmres' else method}"
    if case in ("couple", "diff"):
        return root / f"wor199-verify-{case}-matrix-{method}"
    if case == "marshak":
        suffix = {"native": "native", "fgmres": "lis2"}.get(method, method)
        return root / f"wor199-verify-marshak-thin-{suffix}"
    return root / f"wor199-verify-shock-thin-{'lis' if method == 'fgmres' else method}"


def fields(folder: Path):
    path = sorted(folder.glob("*.fields.*.athdf"))[-1]
    with h5py.File(path) as stream:
        return int(stream.attrs["NumCycles"]), final_field(folder)


def number(line: str, key: str) -> str:
    match = re.search(rf"(?:^|\s){re.escape(key)}=([^\s]+)", line)
    return match.group(1) if match else ""


def analyze(case: str, method: str, root: Path, baseline) -> dict[str, str]:
    folder = setting(case, method, root)
    log = (root / f"{folder.name}.log").read_text(errors="replace")
    lines = log.splitlines()
    lis = [line for line in lines if line.startswith("[LINEAR_LIS_USER]")]
    native = [line for line in lines if line.startswith("[LINEAR_FGMRES]")]
    linear = native if method == "native" else lis
    newton = [line for line in lines if line.startswith("[NR] status=")
              and number(line, "status") != "dt_zero_initialization"]
    timings = []
    for path in sorted(folder.glob("rank_*.time")):
        parts = path.read_text().strip().split(",")
        if len(parts) == 4:
            timings.append(tuple(float(value) for value in parts))
    ended = "Terminating on cycle limit" in log or "Terminating on time limit" in log
    issue = "" if ended else next((line for line in lines if "FATAL ERROR" in line),
                                  "missing normal termination")
    cycles, (final_time, locations, levels, solution) = fields(folder) if ended else (0, (0, None, None, None))
    base_time, base_locations, base_levels, base_solution = baseline
    topology_ok = ended and (locations == base_locations).all() and (levels == base_levels).all()
    difference = scaled_difference(base_solution, solution) if topology_ok else float("nan")
    residual_key = "relative_residual" if method == "native" else "true_relative_residual"
    residuals = [float(number(line, residual_key)) for line in linear]
    targets = [float(number(line, "target")) for line in native]
    statuses_ok = (all(number(line, "status") == "0" for line in lis)
                   and all(number(line, "status") == "converged" for line in newton))
    converged = bool(linear and newton and statuses_ok and residuals
                     and all(value <= 1.000001e-8 for value in residuals)
                     and all(value <= target for value, target in zip(residuals, targets)))
    success = (ended and converged and topology_ok and abs(base_time - final_time) <= 1e-12
               and difference <= 1e-8 and len(timings) == 2)
    if not success and not issue:
        issue = ("solver convergence" if not converged else
                 "topology" if not topology_ok else
                 "final time" if abs(base_time-final_time) > 1e-12 else
                 "field difference" if difference > 1e-8 else
                 "missing rank timing")
    row = {"case": case, "solver": "native_fgmres" if method == "native" else f"lis_{method}",
           "preconditioner": "mg_vcycle" if method in ("native", "fgmres") else "none",
           "ranks": "2", "cycles": str(cycles),
           "final_time": f"{final_time:.17g}" if ended else "",
           "newton_solves": str(len(newton)), "linear_solves": str(len(linear)),
           "inner_iterations_sum": str(sum(int(number(line, "iterations")) for line in linear)),
           "max_relative_residual": f"{max(residuals):.9e}" if residuals else "",
           "residual_kind": "native_reported" if method == "native" else "independent_true",
           "max_newton_final_l2": f"{max(float(number(line, 'final_l2')) for line in newton):.9e}" if newton else "",
           "rank_max_wall_seconds": f"{max(t[0] for t in timings):.3f}" if timings else "",
           "rank_max_rss_mib": f"{max(t[3] for t in timings)/1024:.3f}" if timings else "",
           "field_scaled_diff_vs_native": f"{difference:.9e}" if topology_ok else "",
           "result": "PASS" if success else "FAIL", "failure_reason": "" if success else issue}
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for case in ("couple", "diff", "marshak", "shock", "amr_c3"):
        baseline = final_field(setting(case, "native", args.root))
        for method in ("native", "fgmres", "bicgstab", "orthomin"):
            row = analyze(case, method, args.root, baseline)
            rows.append(row)
            print(case, method, row["result"], row["failure_reason"])
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["result"] != "PASS" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
