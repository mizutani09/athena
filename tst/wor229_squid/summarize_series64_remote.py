#!/usr/bin/env python3
"""Summarize all ranks on SQUID, writing a small transferable receipt.

Run from the SQUID stage root after jobs finish. Full per-rank raw files stay there.
"""
import csv
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from summarize_runs import history


def read_metric(path):
    item = json.loads(path.read_text())
    return (item["wall_seconds"], item["seconds"], len(item["steps"]),
            max(step["newton_iterations"] for step in item["steps"]),
            max(step["newton_l2"] for step in item["steps"]))


def read_rss(path):
    match = re.search(r"maxrss_kb=(\d+)", path.read_text())
    if not match:
        raise ValueError(f"missing RSS in {path}")
    return int(match.group(1))


def read_host(path):
    match = re.search(r"^host=(\S+)", path.read_text(), re.M)
    if not match:
        raise ValueError(f"missing host in {path}")
    return match.group(1)


def summarize_run(run, ranks, nodes, pool):
    files = list(run.glob("performance_rank*.json"))
    resources = list(run.glob("resources_*.txt"))
    placements = list(run.glob("placement_*.txt"))
    if len(files) != ranks or len(resources) != ranks or len(placements) != ranks:
        raise ValueError(f"incomplete rank files in {run}: {len(files)}, {len(resources)}, {len(placements)}")
    wall = 0.0
    seconds = {}
    steps = 999999
    max_newton = -1
    max_l2 = 0.0
    for value, parts, count, newton, l2 in pool.map(read_metric, files):
        wall = max(wall, value)
        steps = min(steps, count)
        max_newton = max(max_newton, newton)
        max_l2 = max(max_l2, l2)
        for name, part in parts.items():
            seconds[name] = max(seconds.get(name, 0.0), part)
    rss = max(pool.map(read_rss, resources))
    distribution = Counter(pool.map(read_host, placements))
    if len(distribution) != nodes or set(distribution.values()) != {64}:
        raise ValueError(f"bad rank placement in {run}: {distribution}")
    stdout = (run / "stdout.log").read_text()
    solves = re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([\d.eE+-]+)", stdout)
    row = dict(run=str(run), ranks=ranks, timed_steps=steps,
               wall_seconds=wall, wall_seconds_per_step=wall / steps,
               max_newton_iterations=max_newton, max_newton_l2=max_l2,
               fgmres_calls=len(solves),
               fgmres_iterations_total=sum(int(x[0]) for x in solves),
               max_fgmres_true_relative_residual=max((float(x[1]) for x in solves), default=""),
               max_rank_rss_kb=rss, success="Terminating on cycle limit" in stdout,
               hosts=";".join(sorted(distribution)))
    for name, value in seconds.items():
        row[name + "_seconds"] = value
    row.update(history(run / "final_weak64.hst"))
    if steps != 90 or not row["success"]:
        raise ValueError(f"incomplete 90-step run {run}")
    return row


def main():
    jobs = []
    rows = []
    wanted = set(sys.argv[1:])
    with ThreadPoolExecutor(max_workers=16) as pool:
        for job in sorted(Path(".").glob("series64_n*_0:*.sqd")):
            if wanted and job.name not in wanted:
                continue
            match = re.fullmatch(r"series64_n(\d+)_0:(\d+)\.sqd", job.name)
            if not match or (job / "complete.txt").read_text().strip() != "PASS":
                continue
            nodes = int(match.group(1))
            ranks = 64 * nodes
            for variant in ("hd", "mhd", "mhd_fld"):
                row = summarize_run(job / variant, ranks, nodes, pool)
                row.update(job=job.name, nodes=nodes, variant=variant)
                rows.append(row)
            jobs.append(dict(job=job.name, nodes=nodes, ranks=ranks,
                             start_local=(job / "start.txt").read_text().strip(),
                             end_local=(job / "end.txt").read_text().strip(),
                             remote_path=str(job.resolve())))
            print("summarized", job, file=sys.stderr, flush=True)
    if not jobs:
        raise SystemExit("no completed jobs")
    for filename, records in (("series64_remote_runs.csv", rows),
                              ("series64_remote_jobs.csv", jobs)):
        fields = list(dict.fromkeys(key for item in records for key in item))
        with open(filename, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
