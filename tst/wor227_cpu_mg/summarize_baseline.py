#!/usr/bin/env python3
"""Summarize a completed WOR-227 XD CPU baseline without raw output files."""
import argparse
import json
import math
from pathlib import Path
import statistics


def spread(values):
    ordered = sorted(values)
    pos = 0.95 * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    p95 = ordered[low] + (ordered[high] - ordered[low]) * (pos - low)
    return {"min": ordered[0], "median": statistics.median(ordered),
            "p95": p95, "max": ordered[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="XD runs/<case>_<jobid> directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = sorted((args.run / "run").glob("performance_rank*.json"))
    if not paths:
        raise SystemExit("No performance_rank*.json files in " + str(args.run))
    records = [json.loads(p.read_text()) for p in paths]
    ranks = sorted(record["rank"] for record in records)
    if ranks != list(range(len(ranks))):
        raise SystemExit("Missing or duplicate rank timing: " + str(ranks))
    names = records[0]["seconds"].keys()
    if any(record["seconds"].keys() != names for record in records):
        raise SystemExit("Timing sections differ across ranks")
    if any(not math.isfinite(value) for record in records
           for value in [record["wall_seconds"], *record["seconds"].values()]):
        raise SystemExit("Nonfinite timing")
    result = {
        "job": args.run.name,
        "ranks": len(ranks),
        "warmup": records[0]["warmup"],
        "measured_steps": len(records[0]["steps"]),
        "wall_seconds_by_rank": spread([r["wall_seconds"] for r in records]),
        "seconds_by_part": {
            name: spread([r["seconds"][name] for r in records]) for name in names
        },
        "step_cycles_equal_across_ranks": len({
            tuple(step["cycle"] for step in record["steps"]) for record in records
        }) == 1,
        "termination_on_cycle_limit": "Terminating on cycle limit"
        in (args.run / "stdout.log").read_text(errors="replace"),
    }
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
