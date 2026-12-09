#!/usr/bin/env python3
"""Summarize matched 3-D FLD 64^3/64-rank vs 32^3/112-rank runs."""
import argparse
import json
from pathlib import Path
import re
from statistics import median


ARMS = ("A1", "B1", "B2", "A2")
HISTORY_FIELDS = ("time", "dt", "mass", "mom1", "mom2", "mom3", "ke1",
                  "ke2", "ke3", "total_energy", "user_mass", "gas_energy",
                  "radiation_energy")


def history(path):
    return [[float(value) for value in line.split()]
            for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"arms": {}}
    histories = {}
    for arm in ARMS:
        run = args.job_dir / arm
        ranks = sorted((json.loads(path.read_text()) for path in
                        run.glob("performance_rank*.json")),
                       key=lambda row: row["rank"])
        expected_ranks = 64 if arm.startswith("A") else 112
        if [row["rank"] for row in ranks] != list(range(expected_ranks)):
            raise SystemExit(f"Missing rank timing in {arm}")
        output = (run / "stdout.log").read_text()
        fgmres = [int(value) for value in re.findall(
            r"^\[LINEAR_FGMRES\] iterations=(\d+)", output, re.M)]
        hst = next(run.glob("*.hst"))
        histories[arm] = history(hst)
        result["arms"][arm] = {
            "ranks": len(ranks), "measured_steps": len(ranks[0]["steps"]),
            "fld_solve_max_seconds": max(row["seconds"]["fld_solve"] for row in ranks),
            "fld_solve_median_seconds": median(row["seconds"]["fld_solve"] for row in ranks),
            "wall_max_seconds": max(row["wall_seconds"] for row in ranks),
            "fgmres_calls": len(fgmres), "fgmres_iterations": sum(fgmres),
            "fgmres_iterations_by_call": fgmres,
            "newton_converged": output.count("[NR] status=converged"),
            "coscheduled_before": (run / "coscheduled_before.txt").read_text().splitlines(),
            "coscheduled_after": (run / "coscheduled_after.txt").read_text().splitlines(),
        }
    reference = histories["A1"]
    for arm in ARMS:
        observed = histories[arm]
        if len(observed) != len(reference) or any(
                len(row) != len(HISTORY_FIELDS) for row in observed):
            raise SystemExit(f"History shape mismatch in {arm}")
        result["arms"][arm]["history_max_absolute_difference_vs_A1"] = {
            field: max(abs(a[col] - b[col]) for a, b in zip(reference, observed))
            for col, field in enumerate(HISTORY_FIELDS)}
    a = median(result["arms"][arm]["fld_solve_max_seconds"] for arm in ("A1", "A2"))
    b = median(result["arms"][arm]["fld_solve_max_seconds"] for arm in ("B1", "B2"))
    result["block32_rank112_over_block64_rank64_fld_solve_ratio"] = b / a
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
