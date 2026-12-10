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
    mass_error = abs(final[names["mass"]] - mass) / abs(mass) if len(rows) > 1 else None
    energy = initial[names["tot-E"]]
    energy_final = final[names["tot-E"]]
    if "Erad" in names:
        energy += initial[names["Erad"]]
        energy_final += final[names["Erad"]]
    return {
        "history_samples": len(rows),
        "last_time": final[names["time"]],
        "mass_relative_error": mass_error,
        "combined_energy_relative_error": (
            abs(energy_final - energy) / abs(energy) if len(rows) > 1 else None
        ),
    }


def summarize(run):
    files = sorted(run.glob("performance_rank*.json"))
    if not files:
        return None
    metrics = [json.loads(path.read_text()) for path in files]
    steps = min(len(item["steps"]) for item in metrics)
    row = {"run": str(run), "ranks": len(metrics), "timed_steps": steps}
    for label in ("start", "end"):
        stamp = run / (label + ".txt")
        row[label + "_time_local"] = stamp.read_text().strip() if stamp.exists() else ""
    for key in ("wall_seconds",):
        row[key] = max(item[key] for item in metrics)
    for key in metrics[0]["seconds"]:
        row[key + "_seconds"] = max(item["seconds"][key] for item in metrics)
    row["wall_seconds_per_step"] = row["wall_seconds"] / steps if steps else None
    row["max_newton_iterations"] = max(
        step["newton_iterations"] for item in metrics for step in item["steps"]
    )
    row["max_newton_l2"] = max(
        step["newton_l2"] for item in metrics for step in item["steps"]
    )
    stdout = (run / "stdout.log").read_text()
    solves = re.findall(
        r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([\d.eE+-]+)",
        stdout,
    )
    row["fgmres_calls"] = len(solves)
    row["fgmres_iterations_total"] = sum(int(item[0]) for item in solves)
    row["fgmres_iterations_per_call"] = (
        row["fgmres_iterations_total"] / len(solves) if solves else None
    )
    row["max_fgmres_true_relative_residual"] = (
        max(float(item[1]) for item in solves) if solves else None
    )
    row.update(history(run / "final_weak64.hst"))
    rss = []
    for path in run.glob("resources*.txt"):
        text = path.read_text()
        match = re.search(r"maxrss_kb=(\d+)", text)
        if match:
            rss.append(int(match.group(1)))
    row["max_rank_rss_kb"] = max(rss) if rss else None
    row["success"] = "Terminating on cycle limit" in stdout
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
