#!/usr/bin/env python3
"""Summarize exploratory same-allocation old-map versus block-mask timings."""
import argparse
import csv
import re
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = []
    for rep in (1, 2, 3):
        for mode in ("map", "mask"):
            root = a.raw / f"{mode}_{rep}"
            text = (root / "mpi-0.log").read_text()
            if "FATAL ERROR" in text or "cycle=12" not in text:
                raise ValueError(f"Invalid run: {root}")
            match = re.search(r"wall_seconds=([0-9.]+)", (root / "time.txt").read_text())
            if not match:
                raise ValueError(f"Missing time: {root}")
            wall = float(match.group(1))
            cpu_match = re.search(r"cpu time used\s*=\s*([0-9.eE+-]+)", text)
            if not cpu_match:
                raise ValueError(f"Missing rank-0 CPU time: {root}")
            rows.append(dict(repeat=rep, mode=mode, wall_seconds=wall,
                             wall_seconds_per_step=wall / 12,
                             rank0_cpu_seconds=float(cpu_match.group(1)),
                             successful_solves=text.count("[NR] status=converged")))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    map_wall = np.array([r["wall_seconds"] for r in rows if r["mode"] == "map"])
    mask_wall = np.array([r["wall_seconds"] for r in rows if r["mode"] == "mask"])
    print("map_median", np.median(map_wall), "mask_median", np.median(mask_wall),
          "paired_mask_over_map", (mask_wall / map_wall).tolist(),
          "median_pair_ratio", np.median(mask_wall / map_wall))


if __name__ == "__main__":
    main()
