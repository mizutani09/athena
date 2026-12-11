#!/usr/bin/env python3
"""Summarize compact SQUID receipts using rank-0 synchronized wall time.

The full per-rank files are retained in the SQUID remote job directory.
"""
import csv
import json
import re
import tarfile
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median, stdev

from summarize_runs import history

here = Path(__file__).resolve().parent
raw = here / "results/raw"
out = here / "results/aggregate"
runs = []
jobs = []
for archive in sorted(raw.glob("series64_n*_receipt.tar.gz")):
    match = re.fullmatch(r"series64_n(\d+)_(\d+)_receipt\.tar\.gz", archive.name)
    if not match:
        continue
    nodes = int(match.group(1))
    jobid = match.group(2)
    root_name = f"series64_n{nodes}_0:{jobid}.sqd"
    with tempfile.TemporaryDirectory(prefix="wor229_series64_receipt_") as temp:
        root = Path(temp)
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            if any(Path(item.name).is_absolute() or ".." in Path(item.name).parts or
                   item.issym() or item.islnk() for item in members):
                raise ValueError(f"unsafe archive {archive}")
            if {Path(item.name).parts[0] for item in members} != {root_name}:
                raise ValueError(f"wrong root in {archive}")
            tar.extractall(root)
        job = root / root_name
        if (job / "complete.txt").read_text().strip() != "PASS":
            raise ValueError(f"incomplete {archive}")
        manifest = (job / "archive_manifest.txt").read_text()
        for variant in ("hd", "mhd", "mhd_fld"):
            for label in ("placement_files", "performance_files", "resource_files"):
                if f"{variant} {label}={64 * nodes}\n" not in manifest:
                    raise ValueError(f"incomplete remote count {archive} {variant} {label}")
            run = job / variant
            metric = json.loads((run / "performance_rank0.json").read_text())
            steps = len(metric["steps"])
            if steps != 90 or "Terminating on cycle limit" not in (run / "stdout.log").read_text():
                raise ValueError(f"incomplete run {run}")
            stdout = (run / "stdout.log").read_text()
            solves = re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([\d.eE+-]+)", stdout)
            rss_match = re.search(r"maxrss_kb=(\d+)", (run / "resources_0.txt").read_text())
            row = dict(job=root_name, nodes=nodes, variant=variant, ranks=64 * nodes,
                       timed_steps=steps, wall_seconds=metric["wall_seconds"],
                       wall_seconds_per_step=metric["wall_seconds"] / steps,
                       max_newton_iterations=max(step["newton_iterations"] for step in metric["steps"]),
                       max_newton_l2=max(step["newton_l2"] for step in metric["steps"]),
                       fgmres_calls=len(solves),
                       fgmres_iterations_total=sum(int(item[0]) for item in solves),
                       max_fgmres_true_relative_residual=max((float(item[1]) for item in solves), default=""),
                       rank0_rss_kb=int(rss_match.group(1)))
            for name, value in metric["seconds"].items():
                row[name + "_seconds"] = value
            row.update(history(run / "final_weak64.hst"))
            runs.append(row)
        start_text = (job / "start.txt").read_text().strip()
        end_text = (job / "end.txt").read_text().strip()
        start = datetime.fromisoformat(start_text.replace(",", "."))
        end = datetime.fromisoformat(end_text.replace(",", "."))
        elapsed = (end - start).total_seconds()
        jobs.append(dict(job=root_name, nodes=nodes, ranks=64 * nodes,
                         start_local=start_text, end_local=end_text,
                         elapsed_seconds=elapsed, node_hours=nodes * elapsed / 3600,
                         archive=archive.name))

if len(jobs) != 28 or len(runs) != 84:
    raise ValueError(f"expected 28 jobs and 84 runs; got {len(jobs)}, {len(runs)}")
grouped = defaultdict(list)
for row in runs:
    grouped[row["nodes"], row["variant"]].append(row)
summary = []
for (nodes, variant), members in sorted(grouped.items()):
    if len(members) != 4:
        raise ValueError(f"expected 4 runs at {nodes} {variant}")
    times = [r["wall_seconds_per_step"] for r in members]
    base = mean(r["wall_seconds_per_step"] for r in grouped[1, variant])
    summary.append(dict(nodes=nodes, ranks=64 * nodes, variant=variant, runs=4,
                        mean_seconds_per_step=mean(times), median_seconds_per_step=median(times),
                        stdev_seconds_per_step=stdev(times),
                        min_seconds_per_step=min(times), max_seconds_per_step=max(times),
                        mean_fld_solve_seconds_per_step=mean(r["fld_solve_seconds"] / 90 for r in members),
                        weak_efficiency_vs_n1_mean=base / mean(times),
                        max_rank0_rss_kb=max(r["rank0_rss_kb"] for r in members),
                        max_fgmres_true_relative_residual=max(
                            (r["max_fgmres_true_relative_residual"] for r in members
                             if r["max_fgmres_true_relative_residual"] != ""), default="")))
for filename, records in (("series64_rank0_runs.csv", runs),
                          ("series64_jobs.csv", jobs), ("series64_summary.csv", summary)):
    fields = list(dict.fromkeys(key for row in records for key in row))
    out.mkdir(parents=True, exist_ok=True)
    with (out / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
print(f"{len(jobs)} jobs, {sum(item['node_hours'] for item in jobs):.4f} measured node-hours")
