#!/usr/bin/env python3
"""Reduce a Mach-5 sizing pilot log without treating it as a shock result."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fields(line):
    return dict(re.findall(r"(\w+)=([^ ]+)", line))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    lines = args.log.read_text().splitlines()
    physical = [fields(line) for line in lines if line.startswith("[NR]")
                and float(fields(line).get("dt", "0")) > 0]
    zero = [line for line in lines if line.startswith("[NR]")
            and float(fields(line).get("dt", "0")) == 0]
    linear = [fields(line) for line in lines
              if line.startswith("[LINEAR_FGMRES]")]
    final = [fields(line) for line in lines if line.startswith("cycle=")]
    if not physical or not linear or not final:
        raise RuntimeError("missing physical Newton, FGMRES, or cycle record")
    resource = args.resources.read_text()
    match = re.search(r"Elapsed \(wall clock\) time .*?: (\d+):(\d+\.\d+)", resource)
    if match is None:
        raise RuntimeError("missing /usr/bin/time wall record")
    wall = 60 * int(match.group(1)) + float(match.group(2))
    end = final[-1]
    result = {
        "kind": "early sizing pilot, not a steady shock solution",
        "log": str(args.log), "log_sha256": sha256(args.log),
        "resources": str(args.resources), "resources_sha256": sha256(args.resources),
        "final_cycle": int(end["cycle"]), "final_time": float(end["time"]),
        "final_dt": float(end["dt"]),
        "launcher_wall_seconds": wall,
        "launcher_wall_seconds_per_cycle": wall / int(end["cycle"]),
        "physical_newton_solves": len(physical),
        "physical_newton_statuses": sorted(set(row["status"] for row in physical)),
        "dt_zero_initialization_statuses": len(zero),
        "worst_final_newton_l2": max(float(row["final_l2"]) for row in physical),
        "worst_final_newton_max": max(float(row["final_max"]) for row in physical),
        "fgmres_calls": len(linear),
        "fgmres_iterations_total": sum(int(row["iterations"]) for row in linear),
        "worst_true_linear_relative_residual": max(
            float(row["relative_residual"]) for row in linear),
        "inexact_accepts": sum(int(row["inexact_accept"]) for row in linear),
        "precision_floor_accepts": sum(
            int(row["precision_floor_accept"]) for row in linear),
        "roundoff_accepts": sum(int(row["roundoff_accepted"]) for row in linear),
        "fatal_log_lines": sum("FATAL ERROR" in line for line in lines),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
