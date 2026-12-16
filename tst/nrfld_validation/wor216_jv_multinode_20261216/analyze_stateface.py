#!/usr/bin/env python3
"""Check all-rank records for the isolated boundary-face moment trial."""
import argparse
import csv
from pathlib import Path
from statistics import median

from analyze_five_timing import summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--directory", default="stateface_timing")
    p.add_argument("--reference", default="gate")
    p.add_argument("--candidate", default="stateface")
    p.add_argument("--nranks", type=int, default=224)
    args = p.parse_args()
    rows = []
    for case in ("wide", "sharp"):
        for rep in (1, 2, 3):
            for mode in (args.reference, args.candidate):
                run = args.raw / args.directory / f"{case}_{mode}_{rep}"
                rows.append({"case": case, "repeat": rep, "mode": mode,
                             **summarize(run, nranks=args.nranks)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for case in ("wide", "sharp"):
        for metric in ("fld_critical_s", "wall_critical_s"):
            ratios = []
            for rep in (1, 2, 3):
                subset = {r["mode"]: r for r in rows
                          if r["case"] == case and r["repeat"] == rep}
                ratios.append(subset[args.candidate][metric]
                              / subset[args.reference][metric])
            print(case, metric, "ratios", ratios,
                  "median", median(ratios), "range", (min(ratios), max(ratios)))


if __name__ == "__main__":
    main()
