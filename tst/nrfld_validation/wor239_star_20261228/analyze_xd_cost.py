#!/usr/bin/env python3
"""Summarize the completed WOR-239 XD A/B/C performance job."""
import csv
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
rows = list(csv.DictReader((root / "xd_timings_376119.csv").open()))
assert len(rows) == 42
for case, cycles in (("sound", 338), ("expansion", 5)):
    data = {(int(row["repeat"]), row["mode"]): row for row in rows
            if row["case"] == case}
    assert len(data) == 21
    assert all(int(row["cycles"]) == cycles for row in data.values())
    print(case)
    for mode in "ABC":
        values = [float(data[i, mode]["cpu_seconds_per_cycle"]) for i in range(7)]
        print(mode, "median_ms", 1000*median(values), "range_ms",
              1000*min(values), 1000*max(values), "fallbacks",
              sorted({int(data[i, mode]["star_fallbacks"]) for i in range(7)}))
    for mode in "BC":
        ratios = [float(data[i, mode]["cpu_seconds_per_cycle"])
                  / float(data[i, "A"]["cpu_seconds_per_cycle"])
                  for i in range(7)]
        print(mode, "paired_ratio", median(ratios), min(ratios), max(ratios))
