#!/usr/bin/env python3
"""Summarize matched XD timing ranks for the WOR-202 collapse replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median


ARMS = ("base", "adaptive_off", "adaptive_on")


def load_arm(root: Path, arm: str) -> dict:
    run = root / arm
    paths = sorted((run / "out").glob("performance_rank*.json"))
    ranks = {int(p.stem.removeprefix("performance_rank")): json.loads(p.read_text())
             for p in paths}
    if sorted(ranks) != list(range(64)):
        raise ValueError(f"expected 64 timing ranks in {run}, found {len(ranks)}")
    cycles = [step["cycle"] for step in ranks[0]["steps"]]
    for rank, record in ranks.items():
        if [s["cycle"] for s in record["steps"]] != cycles:
            raise ValueError(f"cycle mismatch on rank {rank} of {arm}")
        if any(s["newton_reason"] != "converged" for s in record["steps"]):
            raise ValueError(f"non-strict Newton result on rank {rank} of {arm}")
    resources = dict(line.split("=", 1) for line in (run / "resources.txt").read_text().splitlines())
    names = ranks[0]["seconds"].keys()
    phase = {name: {"mean": mean(r["seconds"][name] for r in ranks.values()),
                    "median": median(r["seconds"][name] for r in ranks.values()),
                    "max": max(r["seconds"][name] for r in ranks.values())}
             for name in names}
    timed_max = max(r["wall_seconds"] for r in ranks.values())
    return {"slurm_wall_seconds": float(resources["wall_seconds"]),
            "timed_max_rank_seconds": timed_max,
            "outside_timed_window_seconds": float(resources["wall_seconds"]) - timed_max,
            "cycles": cycles, "iterations": [s["newton_iterations"] for s in ranks[0]["steps"]],
            "phases": phase, "ranks": ranks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    runs = {arm: load_arm(args.run, arm) for arm in ARMS}
    base = runs["base"]
    for arm in ARMS[1:]:
        if runs[arm]["cycles"] != base["cycles"] or runs[arm]["iterations"] != base["iterations"]:
            raise ValueError(f"different cycle or Newton work in {arm}")
    summary = {arm: {key: value for key, value in run.items() if key != "ranks"}
               for arm, run in runs.items()}
    for arm in ARMS[1:]:
        run = runs[arm]
        summary[arm]["delta_vs_base"] = {
            "slurm_wall_seconds": run["slurm_wall_seconds"] - base["slurm_wall_seconds"],
            "timed_max_rank_seconds": run["timed_max_rank_seconds"] - base["timed_max_rank_seconds"],
            "outside_timed_window_seconds": run["outside_timed_window_seconds"]
                                            - base["outside_timed_window_seconds"],
            "phase_rank_mean_seconds": {name: run["phases"][name]["mean"]
                                        - base["phases"][name]["mean"]
                                        for name in base["phases"]},
        }
    out = args.run / "phase_comparison.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(out)
    for arm in ARMS:
        run = summary[arm]
        print(arm, "slurm", run["slurm_wall_seconds"], "timed", run["timed_max_rank_seconds"],
              "outside", run["outside_timed_window_seconds"])
        print("  rank-mean phases", {name: round(value["mean"], 3)
                                      for name, value in run["phases"].items()})
        if arm != "base":
            print("  phase deltas", {name: round(value, 3) for name, value in
                                     run["delta_vs_base"]["phase_rank_mean_seconds"].items()})


if __name__ == "__main__":
    main()
