#!/usr/bin/env python3
"""Regenerate raw and median/IQR tables from SQUID strong-scaling receipts."""
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys

root = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
target_time = 0.062409593225089162
codes = ("athena", "ramses", "amrvac", "castro")


def percentile(values, fraction):
    values = sorted(values)
    p = (len(values) - 1) * fraction
    lo = math.floor(p)
    hi = math.ceil(p)
    return values[lo] * (hi - p) + values[hi] * (p - lo) if lo != hi else values[lo]


def read_hashes(path):
    if not path.exists():
        return ("", "")
    lines = path.read_text().splitlines()
    return tuple(line.split()[0] for line in lines[:2])


rows = []
for allocation in sorted((root / "strong_runs").glob("*")):
    layout = allocation / "layout.txt"
    if not layout.exists():
        continue
    fields = dict(item.split("=", 1) for item in layout.read_text().split())
    for code in codes:
        run = allocation / code
        if not run.exists():
            continue
        exit_path = run / "exit_code.txt"
        exit_code = exit_path.read_text().strip() if exit_path.exists() else ""
        wall = re.search(r"wall_s=([0-9.]+)", (run / "time.txt").read_text()) if (run / "time.txt").exists() else None
        metrics = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else None
        t = initial = final = energy = ""
        if metrics:
            keys = sorted(metrics)
            first, last = metrics[keys[0]], metrics[keys[-1]]
            t = last.get("time", last.get("time_code", ""))
            initial = max(first["normalized_l2"].values())
            final = max(last["normalized_l2"].values())
            energy = last.get("mean_total_energy_change_from_initial",
                              last.get("mean_total_internal_energy_drift", ""))
        validated = (exit_code == "0" and wall is not None and metrics is not None and
                     abs(t - target_time) < 1e-10 and initial < 1e-5 and
                     math.isfinite(final) and final <= 0.1 and
                     (energy == "" or abs(energy) < 1e-8))
        binary_hash, input_hash = read_hashes(run / "source_input_binary.sha256")
        rows.append({
            "job_id": allocation.name, "trial": fields.get("trial", ""),
            "nodes": fields["nodes"], "ranks": fields["ranks"],
            "ranks_per_node": fields["ranks_per_node"], "code": code,
            "start": (run / "start.txt").read_text().strip() if (run / "start.txt").exists() else "",
            "end": (run / "end.txt").read_text().strip() if (run / "end.txt").exists() else "",
            "binary_sha256": binary_hash, "input_sha256": input_hash,
            "exit_code": exit_code, "wall_s": float(wall.group(1)) if wall else "",
            "final_time": t, "initial_max_l2": initial,
            "final_max_l2": final, "energy_drift": energy,
            "validated": int(validated),
        })

raw_path = out / "crosscode_strong_runs.csv"
keys = list(rows[0]) if rows else ["job_id", "code"]
with raw_path.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)

groups = {}
for row in rows:
    if row["validated"]:
        groups.setdefault((row["code"], int(row["nodes"])), []).append(row)

summary = []
for (code, nodes), items in sorted(groups.items()):
    times = [item["wall_s"] for item in items]
    base = [item["wall_s"] for item in groups.get((code, 1), [])]
    median = statistics.median(times)
    base_median = statistics.median(base) if base else math.nan
    summary.append({
        "code": code, "nodes": nodes, "ranks": nodes * 64,
        "n_validated": len(times), "wall_median_s": median,
        "wall_q1_s": percentile(times, 0.25),
        "wall_q3_s": percentile(times, 0.75),
        "speedup_from_medians": base_median / median,
        "strong_efficiency": base_median / (nodes * median),
        "throughput_median_cells_per_s": statistics.median(256**3 / t for t in times),
        "final_max_l2_median": statistics.median(item["final_max_l2"] for item in items),
    })
summary_path = out / "crosscode_strong_median_iqr.csv"
with summary_path.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(summary[0]) if summary else ["code", "nodes"])
    writer.writeheader()
    writer.writerows(summary)
print(raw_path)
print(summary_path)
