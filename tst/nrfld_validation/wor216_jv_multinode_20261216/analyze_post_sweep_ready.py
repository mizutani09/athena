#!/usr/bin/env python3
"""Audit 560-rank post-smoothing screens and final guarded candidate runs."""
import argparse
import csv
import re
from pathlib import Path
from statistics import median

from analyze_five_timing import summarize


def check_post(run, expected):
    log = (run / "mpi-0.log").read_text()
    found = re.search(r"\[SCHUR_DRIVER\].*post_schur_smooth=(\d+)", log)
    if found is None or int(found.group(1)) != expected:
        raise ValueError(f"wrong post sweep count in {run}: {found}")
    if (run / "status.txt").read_text().strip() != "returncode=0":
        raise ValueError(f"failed status in {run}")


def row(run, cohort, case, mode, post, repeat):
    check_post(run, post)
    return {"cohort": cohort, "case": case, "mode": mode,
            "post_schur_smooth": post, "repeat": repeat, **summarize(run)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--include-ready", action="store_true")
    args = p.parse_args()
    rows = []
    for case in ("wide", "sharp"):
        for post in (1, 2, 4, 8):
            for cohort, mode in (("smooth_sweep5", "off"),
                                 ("guard_smooth_sweep5", "on")):
                run = args.raw / cohort / f"{case}_post{post}"
                rows.append(row(run, cohort, case, mode, post, 1))
    if args.include_ready:
        for case in ("wide", "sharp"):
            for repeat in (1, 2, 3):
                for mode, post in (("off", 16), ("on", 0)):
                    run = args.raw / f"guard_ready5_{case}_60" / f"{mode}_{repeat}"
                    rows.append(row(run, "guard_ready5", case, mode, post,
                                    repeat))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for case in ("wide", "sharp"):
        if args.include_ready:
            for metric in ("fld_critical_s", "wall_critical_s"):
                pair_ratios = []
                for repeat in (1, 2, 3):
                    pair = {r["mode"]: r for r in rows if r["cohort"] == "guard_ready5"
                            and r["case"] == case and r["repeat"] == repeat}
                    pair_ratios.append(pair["on"][metric] / pair["off"][metric])
                print(case, metric, "guard_ready5 on/off paired", pair_ratios,
                      "median", median(pair_ratios),
                      "range", (min(pair_ratios), max(pair_ratios)))


if __name__ == "__main__":
    main()
