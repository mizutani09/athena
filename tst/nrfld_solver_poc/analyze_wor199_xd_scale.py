#!/usr/bin/env python3
"""Summarize paired XD native/Lis sample or fixed-restart 3D runs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import statistics


def extract(log: str, key: str) -> float | None:
    match = re.search(rf"\b{key}=([0-9.eE+-]+)", log)
    return float(match.group(1)) if match else None


def run_row(folder: Path, workload: str, nodes: int, ranks: int,
            linear_tol: float, nonlinear_tol: float) -> dict:
    method = folder.name.split("_r")[0]
    log = (folder / "stdout.log").read_text(errors="replace")
    err = (folder / "stderr.log").read_text(errors="replace")
    locations = (folder / "output") if workload in ("collapse", "convection") else folder
    profiles = sorted(locations.glob("performance_rank*.json"))
    rank_data = [json.loads(path.read_text()) for path in profiles]
    walls = [float(row["wall_seconds"]) for row in rank_data]
    steps = len(rank_data[0]["steps"]) if rank_data else 0
    cells = rank_data[0]["steps"][0]["global_cells"] if steps else None
    native = method in ("native", "old_native", "arch_native")
    linear_key = "LINEAR_FGMRES" if native else "LINEAR_LIS_USER"
    linear = [line for line in log.splitlines() if line.startswith(f"[{linear_key}]")]
    residual_key = "relative_residual" if native else "true_relative_residual"
    residuals = [extract(line, residual_key) for line in linear]
    iterations = [extract(line, "iterations") for line in linear]
    rss = []
    for path in folder.glob("rank_*.time"):
        fields = path.read_text().strip().split(",")
        if len(fields) == 4:
            rss.append(int(fields[3]))
    newton_steps = [step for row in rank_data for step in row["steps"]]
    max_newton_l2 = max((step.get("newton_l2", 0) for step in newton_steps), default=None)
    max_newton_max = max((step.get("newton_max", 0) for step in newton_steps), default=None)
    status = (folder / "status").read_text().strip() if (folder / "status").exists() else "missing"
    passed = bool(status == "0" and "Terminating on cycle limit" in log
                  and "FATAL ERROR" not in log + err
                  and "accepted_relaxed" not in log + err
                  and len(rank_data) == ranks and len(rss) == ranks and steps > 0
                  and all(r is not None and r <= 1.000001*linear_tol for r in residuals)
                  and max_newton_l2 is not None
                  and max_newton_l2 <= 1.000001*nonlinear_tol)
    return {"workload": workload, "folder": str(folder), "method": method,
            "nodes": nodes, "ranks": ranks, "passed": passed, "status": status,
            "measured_steps": steps, "global_cells": cells,
            "wall_max_seconds": max(walls) if walls else None,
            "seconds_per_step": max(walls)/steps if walls and steps else None,
            "wall_rank_min": min(walls) if walls else None,
            "wall_rank_median": statistics.median(walls) if walls else None,
            "wall_rank_max": max(walls) if walls else None,
            "rss_rank_max_kib": max(rss) if rss else None,
            "rss_rank_median_kib": statistics.median(rss) if rss else None,
            "max_nonlinear_l2": max_newton_l2,
            "max_nonlinear_max": max_newton_max,
            "linear_solves": len(linear),
            "linear_iterations": int(sum(i for i in iterations if i is not None)),
            "max_true_linear_residual": max((r for r in residuals if r is not None), default=None),
            "rank_profiles": len(rank_data), "rank_rss_files": len(rss)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runroot", type=Path)
    p.add_argument("--workload", choices=("sample", "collapse", "convection"), required=True)
    p.add_argument("--nodes", type=int, required=True)
    p.add_argument("--ranks", type=int, required=True)
    p.add_argument("--linear-tol", type=float, default=1e-8)
    p.add_argument("--nonlinear-tol", type=float, default=1e-8)
    args = p.parse_args()
    rows = [run_row(folder, args.workload, args.nodes, args.ranks,
                    args.linear_tol, args.nonlinear_tol)
            for folder in sorted(args.runroot.glob("*_r*")) if folder.is_dir()]
    if not rows:
        raise SystemExit("No run directories found")
    with (args.runroot / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.runroot / "summary.json").write_text(json.dumps(rows, indent=2)+"\n")
    for row in rows:
        print(row["method"], row["passed"], row["seconds_per_step"],
              row["linear_iterations"], row["max_true_linear_residual"])


if __name__ == "__main__":
    main()
