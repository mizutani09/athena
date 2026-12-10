#!/usr/bin/env python3
"""Summarize raw SQUID pilot/weak-scaling runs without discarding outliers."""
import csv
import json
import re
import sys
from pathlib import Path


def history(path):
    lines = path.read_text().splitlines()
    header = next((line for line in lines if "[1]=" in line), "")
    labels = re.findall(r"\[(\d+)\]=([^\s]+)", header)
    names = {name: int(index) - 1 for index, name in labels}
    rows = [[float(x) for x in line.split()] for line in lines if line and not line.startswith("#")]
    initial, final = rows[0], rows[-1]
    mass = initial[names["mass"]]
    mass_error = abs(final[names["mass"]] - mass) / abs(mass)
    energy = initial[names["tot-E"]]
    energy_final = final[names["tot-E"]]
    if "Erad" in names:
        energy += initial[names["Erad"]]
        energy_final += final[names["Erad"]]
    return {
        "last_time": final[names["time"]],
        "mass_relative_error": mass_error,
        "combined_energy_relative_error": abs(energy_final - energy) / abs(energy),
    }


def summarize(run):
    files = sorted(run.glob("performance_rank*.json"))
    if not files:
        return None
    metrics = [json.loads(path.read_text()) for path in files]
    steps = min(len(item["steps"]) for item in metrics)
    row = {"run": str(run), "ranks": len(metrics), "timed_steps": steps}
    for key in ("wall_seconds",):
        row[key] = max(item[key] for item in metrics)
    for key in metrics[0]["seconds"]:
        row[key + "_seconds"] = max(item["seconds"][key] for item in metrics)
    row["wall_seconds_per_step"] = row["wall_seconds"] / steps if steps else None
    row["max_newton_iterations"] = max(
        step["newton_iterations"] for item in metrics for step in item["steps"]
    )
    row.update(history(run / "final_weak64.hst"))
    rss = []
    for path in run.glob("resources*.txt"):
        text = path.read_text()
        match = re.search(r"maxrss_kb=(\d+)", text)
        if match:
            rss.append(int(match.group(1)))
    row["max_rank_rss_kb"] = max(rss) if rss else None
    row["success"] = "Terminating on cycle limit" in (run / "stdout.log").read_text()
    return row


def main():
    roots = [Path(arg) for arg in sys.argv[1:]]
    runs = sorted({p.parent for root in roots for p in root.rglob("performance_rank0.json")})
    rows = []
    for run in runs:
        row = summarize(run)
        if row:
            rows.append(row)
    if not rows:
        raise SystemExit("no completed performance runs found")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(sys.stdout, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
