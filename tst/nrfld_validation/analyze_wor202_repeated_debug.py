#!/usr/bin/env python3
"""Summarize balanced, CPU-bound XD collapse repeats by source and option."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from analyze_wor202_phase_debug import load_arm


ARMS = ("base_a", "adaptive_off_a", "adaptive_on_a",
        "adaptive_on_b", "adaptive_off_b", "base_b")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    runs = {arm: load_arm(args.run, arm) for arm in ARMS}
    cycles = runs[ARMS[0]]["cycles"]
    iterations = runs[ARMS[0]]["iterations"]
    if any(run["cycles"] != cycles or run["iterations"] != iterations
           for run in runs.values()):
        raise ValueError("cycle or Newton work mismatch")
    report = {arm: {key: value for key, value in run.items() if key != "ranks"}
              for arm, run in runs.items()}
    groups = {"base": ("base_a", "base_b"),
              "adaptive_off": ("adaptive_off_a", "adaptive_off_b"),
              "adaptive_on": ("adaptive_on_a", "adaptive_on_b")}
    report["groups"] = {key: {"timed_seconds": [runs[arm]["timed_max_rank_seconds"]
                                                   for arm in arms],
                               "fld_solve_seconds": [runs[arm]["phases"]["fld_solve"]["mean"]
                                                     for arm in arms],
                               "fld_solve_mean": mean(runs[arm]["phases"]["fld_solve"]["mean"]
                                                      for arm in arms)}
                        for key, arms in groups.items()}
    base = report["groups"]["base"]["fld_solve_mean"]
    for key in ("adaptive_off", "adaptive_on"):
        report["groups"][key]["fld_solve_change_vs_base_percent"] = 100 * (
            report["groups"][key]["fld_solve_mean"] / base - 1)
    out = args.run / "repeated_comparison.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out)
    for arm in ARMS:
        run = report[arm]
        print(arm, "slurm", run["slurm_wall_seconds"],
              "timed", round(run["timed_max_rank_seconds"], 3),
              "fld", round(run["phases"]["fld_solve"]["mean"], 3))
    for group, value in report["groups"].items():
        print(group, value)


if __name__ == "__main__":
    main()
