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
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--modes", nargs=2, default=("map", "mask"))
    a = p.parse_args()
    rows = []
    for rep in (1, 2, 3):
        for mode in a.modes:
            root = a.raw / f"{mode}_{rep}"
            text = (root / "mpi-0.log").read_text()
            if "FATAL ERROR" in text or f"cycle={a.steps}" not in text:
                raise ValueError(f"Invalid run: {root}")
            match = re.search(r"wall_seconds=([0-9.]+)", (root / "time.txt").read_text())
            if not match:
                raise ValueError(f"Missing time: {root}")
            wall = float(match.group(1))
            cpu_match = re.search(r"cpu time used\s*=\s*([0-9.eE+-]+)", text)
            if not cpu_match:
                raise ValueError(f"Missing rank-0 CPU time: {root}")
            rows.append(dict(repeat=rep, mode=mode, wall_seconds=wall,
                             wall_seconds_per_step=wall / a.steps,
                             rank0_cpu_seconds=float(cpu_match.group(1)),
                             successful_solves=text.count("[NR] status=converged")))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    first = np.array([r["wall_seconds"] for r in rows if r["mode"] == a.modes[0]])
    second = np.array([r["wall_seconds"] for r in rows if r["mode"] == a.modes[1]])
    print(a.modes[0] + "_median", np.median(first),
          a.modes[1] + "_median", np.median(second),
          "paired_" + a.modes[1] + "_over_" + a.modes[0],
          (second / first).tolist(), "median_pair_ratio", np.median(second / first))


if __name__ == "__main__":
    main()
