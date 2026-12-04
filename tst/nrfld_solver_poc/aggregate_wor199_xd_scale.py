#!/usr/bin/env python3
"""Aggregate completed paired 3D weak-scaling runs; omit short pilots."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import statistics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-steps", type=int, default=20)
    parser.add_argument("--min-reps", type=int, default=3)
    args = parser.parse_args()
    groups: dict[tuple[str, str, int, str], list[dict]] = {}
    for root in args.runs.iterdir():
        match = re.fullmatch(
            r"sample(_mhd)?(?:_(fgmres|gmres|bicgstab)_(mg_vcycle|jacobi|none))?_(\d+)n_\d+",
            root.name)
        if not match or not (root / "summary.csv").exists():
            continue
        variant = "MHD" if match.group(1) else "HD"
        config = f"{match.group(2) or 'fgmres'}_{match.group(3) or 'mg_vcycle'}"
        nodes = int(match.group(4))
        for row in csv.DictReader((root / "summary.csv").open()):
            if row["passed"] != "True" or int(row["measured_steps"]) < args.min_steps:
                continue
            groups.setdefault((variant, config, nodes, row["method"]), []).append(row)
    result = []
    for (variant, config, nodes, method), values in sorted(groups.items()):
        if len(values) < args.min_reps:
            continue
        times = [float(row["seconds_per_step"]) for row in values]
        iters = {int(row["linear_iterations"]) for row in values}
        result.append({
            "variant": variant, "config": config, "nodes": nodes,
            "ranks": int(values[0]["ranks"]),
            "method": method, "repetitions": len(values),
            "seconds_per_step_median": statistics.median(times),
            "seconds_per_step_min": min(times),
            "seconds_per_step_max": max(times),
            "linear_iterations": ",".join(map(str, sorted(iters))),
            "max_true_linear_residual": max(float(row["max_true_linear_residual"])
                                             for row in values),
            "rss_rank_max_kib": max(int(row["rss_rank_max_kib"]) for row in values),
            "weak_efficiency_vs_1n": "",
            "native_over_lis_speedup": "",
        })
    lookup = {(r["variant"], r["config"], r["nodes"], r["method"]): r
              for r in result}
    for row in result:
        baseline = lookup.get((row["variant"], row["config"], 1, row["method"]))
        if baseline:
            row["weak_efficiency_vs_1n"] = (
                baseline["seconds_per_step_median"] / row["seconds_per_step_median"])
        native = lookup.get((row["variant"], row["config"], row["nodes"], "native"))
        lis = lookup.get((row["variant"], row["config"], row["nodes"], "lis"))
        if native and lis:
            row["native_over_lis_speedup"] = (
                native["seconds_per_step_median"] / lis["seconds_per_step_median"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]) if result else [],
                                lineterminator="\n")
        if result:
            writer.writeheader()
            writer.writerows(result)
    for row in result:
        print(row["variant"], row["config"], row["nodes"], row["method"],
              f'{row["seconds_per_step_median"]:.3f}',
              f'{row["weak_efficiency_vs_1n"]:.3f}'
              if row["weak_efficiency_vs_1n"] != "" else "n/a",
              f'{row["native_over_lis_speedup"]:.3f}'
              if row["native_over_lis_speedup"] != "" else "n/a")


if __name__ == "__main__":
    main()
