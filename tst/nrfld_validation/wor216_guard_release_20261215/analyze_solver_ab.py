#!/usr/bin/env python3
"""Summarize rank-resolved PerformanceTimer output from xd_flagfast_solver_timing.sbatch.

The critical path is the maximum across ranks, never the rank-0 time.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read_run(directory):
    files = sorted(directory.glob("performance_rank*.json"))
    if len(files) != 112:
        raise ValueError(f"{directory}: expected 112 rank files, got {len(files)}")
    data = [json.loads(path.read_text()) for path in files]
    ranks = {d["rank"] for d in data}
    if ranks != set(range(112)):
        raise ValueError(f"{directory}: rank set is incomplete")
    for d in data:
        if d["warmup"] != 5 or len(d["steps"]) != 55:
            raise ValueError(f"{directory}: incorrect measurement interval")
        if any(s["newton_reason"] != "converged" for s in d["steps"]):
            raise ValueError(f"{directory}: unconverged step")
    walls = [d["wall_seconds"] for d in data]
    solves = [d["seconds"]["fld_solve"] for d in data]
    return {
        "wall_critical_s": max(walls),
        "wall_rank_median_s": median(walls),
        "fld_solve_critical_s": max(solves),
        "fld_solve_rank_median_s": median(solves),
        "fld_solve_fraction_critical": max(solves) / max(walls),
        "newton_iterations_per_step": data[0]["steps"][0]["newton_iterations"],
        "n_steps": 55,
        "n_ranks": 112,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for rep in range(1, 4):
        for mode in ("default", "guard"):
            d = args.raw / f"{mode}_{rep}"
            row = {"repeat": rep, "mode": mode, **read_run(d)}
            rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key in ("wall_critical_s", "fld_solve_critical_s"):
        ratios = []
        for rep in range(1, 4):
            a = next(r[key] for r in rows if r["repeat"] == rep and r["mode"] == "default")
            b = next(r[key] for r in rows if r["repeat"] == rep and r["mode"] == "guard")
            ratios.append(b / a)
        print(key, "paired ratios:", ratios, "median:", median(ratios))


if __name__ == "__main__":
    main()
