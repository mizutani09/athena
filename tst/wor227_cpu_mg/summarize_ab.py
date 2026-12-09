#!/usr/bin/env python3
"""Summarize a WOR-227 A1/B1/B2/A2 job and compare its history values."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics


def performance(run):
    files = sorted(run.glob("performance_rank*.json"))
    if len(files) != 8:
        raise ValueError(f"Expected 8 rank records in {run}, found {len(files)}")
    records = [json.loads(file.read_text()) for file in files]
    if sorted(record["rank"] for record in records) != list(range(8)):
        raise ValueError(f"Missing or duplicated ranks in {run}")
    if len({tuple(step["cycle"] for step in r["steps"]) for r in records}) != 1:
        raise ValueError(f"Different cycle lists among ranks in {run}")
    names = records[0]["seconds"]
    steps = records[0]["steps"]
    log = (run / "stdout.log").read_text(errors="replace")
    fgmres = [dict(re.findall(r"(\w+)=([^ ]+)", line))
              for line in log.splitlines() if line.startswith("[LINEAR_FGMRES] ")]
    newton_statuses = [match.group(1) for match in
                       re.finditer(r"(?m)^\[NR\] status=([^ ]+)", log)]
    result = {"wall_critical_s": max(r["wall_seconds"] for r in records),
              "measured_cycles": len(steps),
              "newton_iterations_rank0": sum(s["newton_iterations"] for s in steps),
              "newton_max_l2_all_ranks": max(
                  (s["newton_l2"] for r in records for s in r["steps"]), default=0),
              "newton_max_norm_all_ranks": max(
                  (s["newton_max"] for r in records for s in r["steps"]), default=0),
              "newton_reasons": sorted({
                  s["newton_reason"] for r in records for s in r["steps"]}),
              "newton_iterations_equal_across_ranks": len({
                  tuple(s["newton_iterations"] for s in r["steps"]) for r in records}) == 1,
              "fgmres_calls": len(fgmres),
              "fgmres_iterations": sum(int(row["iterations"]) for row in fgmres),
              "fgmres_max_residual_over_target": max(
                  (float(row["relative_residual"]) / float(row["target"])
                   for row in fgmres), default=0),
              "newton_log_statuses": sorted(set(newton_statuses)),
              "sections_critical_s": {
                  name: max(r["seconds"][name] for r in records) for name in names}}
    if any(not math.isfinite(v) for v in [result["wall_critical_s"],
                                          result["newton_max_l2_all_ranks"],
                                          result["newton_max_norm_all_ranks"],
                                          result["fgmres_max_residual_over_target"],
                                          *result["sections_critical_s"].values()]):
        raise ValueError(f"Nonfinite timing in {run}")
    return result


def history(run):
    files = list(run.glob("*.hst"))
    if len(files) != 1:
        raise ValueError(f"Expected one history file in {run}")
    rows = [[float(value) for value in line.split()]
            for line in files[0].read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError(f"Missing or malformed history in {run}")
    return files[0].read_bytes(), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    labels = ("A1", "B1", "B2", "A2")
    runs = {label: args.job / "runs" / label for label in labels}
    if (args.job / "complete").read_text().strip() != "PASS":
        raise ValueError("Job has no PASS marker")
    timings = {label: performance(run) for label, run in runs.items()}
    histories = {label: history(run) for label, run in runs.items()}
    dimensions = {(len(rows), len(rows[0])) for _, rows in histories.values()}
    if len(dimensions) != 1:
        raise ValueError("History dimensions differ")
    baseline = histories["A1"][1]
    max_absolute = max(abs(a - b)
                       for _, rows in histories.values()
                       for row_a, row_b in zip(baseline, rows)
                       for a, b in zip(row_a, row_b))
    case = "gravity_solve" if "gravity" in args.job.name else "fld_solve"
    a = [timings[label]["sections_critical_s"][case] for label in ("A1", "A2")]
    b = [timings[label]["sections_critical_s"][case] for label in ("B1", "B2")]
    result = {"job": args.job.name, "runs": timings,
              "history_identical_bytes": len({blob for blob, _ in histories.values()}) == 1,
              "history_max_absolute_difference": max_absolute,
              "section": case, "A_section_median_s": statistics.median(a),
              "B_section_median_s": statistics.median(b),
              "B_over_A": statistics.median(b) / statistics.median(a)}
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
