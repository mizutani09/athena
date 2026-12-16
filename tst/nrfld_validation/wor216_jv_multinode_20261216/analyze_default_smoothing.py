#!/usr/bin/env python3
"""Audit five-node runs with the solver's AMR post-smoothing default."""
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
        for rep in (1, 2, 3):
            for mode in ("base", "gate", "face"):
                run = args.raw / f"default5_{case}_60" / f"{mode}_{rep}"
                rows.append({"case": case, "repeat": rep, "mode": mode,
                             **summarize(run)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for case in ("wide", "sharp"):
        for mode in ("gate", "face"):
            for metric in ("fld_critical_s", "wall_critical_s"):
                ratios = []
                for rep in (1, 2, 3):
                    pair = {r["mode"]: r for r in rows
                            if r["case"] == case and r["repeat"] == rep}
                    ratios.append(pair[mode][metric] / pair["base"][metric])
                print(case, mode, metric, ratios, "median", median(ratios),
                      "range", (min(ratios), max(ratios)))


if __name__ == "__main__":
    main()
