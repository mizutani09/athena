#!/usr/bin/env python3
"""Check all-rank timing records and summarize paired five-node guard runs with post_schur_smooth=16."""
import argparse
import csv
from pathlib import Path
from statistics import median

from analyze_five_timing import summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = []
    for case in ("wide", "sharp"):
        directory = args.raw / f"guard_default5_{case}_60"
        if not directory.exists():
            continue
        for repeat in (1, 2, 3):
            for mode in ("off", "on"):
                run = directory / f"{mode}_{repeat}"
                rows.append({"case": case, "repeat": repeat, "mode": mode,
                             **summarize(run)})
    if not rows:
        raise ValueError("no completed guard runs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for case in sorted({r["case"] for r in rows}):
        for metric in ("fld_critical_s", "wall_critical_s"):
            ratios = []
            for repeat in (1, 2, 3):
                subset = {r["mode"]: r for r in rows
                          if r["case"] == case and r["repeat"] == repeat}
                ratios.append(subset["on"][metric] / subset["off"][metric])
            print(case, metric, "paired_ratios", ratios,
                  "median", median(ratios), "range", (min(ratios), max(ratios)))


if __name__ == "__main__":
    main()
