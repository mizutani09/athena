#!/usr/bin/env python3
"""Regenerate the 76-rank/node scale tables from preserved SQUID raw archives."""
import argparse
import csv
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, median, stdev


def write_csv(path, rows):
    if not rows:
        raise ValueError("no rows for " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def elapsed_seconds(job):
    def stamp(name):
        return datetime.fromisoformat((job / name).read_text().strip().replace(",", "."))
    return (stamp("end.txt") - stamp("start.txt")).total_seconds()


def summarize(archive, script, scratch):
    match = re.fullmatch(r"full76_n(\d+)(?:_(\d+))?_raw\.tar\.gz", archive.name)
    if not match:
        raise ValueError("unexpected archive: " + str(archive))
    nodes = int(match.group(1))
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        if any(Path(item.name).is_absolute() or ".." in Path(item.name).parts or
               item.issym() or item.islnk() for item in members):
            raise ValueError("unsafe archive: " + str(archive))
        roots = {Path(item.name).parts[0] for item in members}
        if len(roots) != 1:
            raise ValueError("ambiguous archive root: " + str(archive))
        root = next(iter(roots))
        root_match = re.fullmatch(r"full76_n{}_0:(\d+)\.sqd".format(nodes), root)
        if not root_match or (match.group(2) and root_match.group(1) != match.group(2)):
            raise ValueError("unexpected job root: " + root)
        tar.extractall(scratch)
    job = scratch / root
    if (job / "complete.txt").read_text().strip() != "PASS":
        raise ValueError("incomplete job: " + root)
    result = subprocess.run([sys.executable, str(script), root], cwd=scratch,
                            check=True, capture_output=True, text=True)
    runs = list(csv.DictReader(result.stdout.splitlines()))
    if {Path(row["run"]).name for row in runs} != {"hd", "mhd", "mhd_fld"}:
        raise ValueError("missing variant: " + root)
    hosts = None
    for row in runs:
        variant = Path(row["run"]).name
        run = job / variant
        placement = [re.search(r"^host=(\S+)", path.read_text(), re.M).group(1)
                     for path in run.glob("placement_*.txt")]
        distribution = Counter(placement)
        if len(distribution) != nodes or set(distribution.values()) != {76}:
            raise ValueError("bad rank placement: " + str(run))
        if hosts is None:
            hosts = ";".join(sorted(distribution))
        if int(row["ranks"]) != 76 * nodes or int(row["timed_steps"]) != 90 or row["success"] != "True":
            raise ValueError("incomplete run: " + str(run))
        row.update({"job": root, "nodes": nodes, "variant": variant})
    elapsed = elapsed_seconds(job)
    record = {"job": root, "nodes": nodes, "ranks": 76 * nodes,
              "elapsed_seconds": elapsed, "node_hours": nodes * elapsed / 3600,
              "start_local": (job / "start.txt").read_text().strip(),
              "end_local": (job / "end.txt").read_text().strip(), "hosts": hosts,
              "archive": archive.name}
    return runs, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path(__file__).resolve().parent / "results/raw")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results/aggregate")
    args = parser.parse_args()
    archives = sorted((path for path in args.raw_dir.glob("full76_n*_raw.tar.gz")
                       if re.fullmatch(r"full76_n\d+(?:_\d+)?_raw\.tar\.gz", path.name)),
                      key=lambda path: (int(re.search(r"full76_n(\d+)", path.name).group(1)),
                                        path.name))
    if not archives:
        raise SystemExit("no full76 raw archives")
    script = Path(__file__).resolve().parent / "summarize_runs.py"
    runs, jobs = [], []
    with tempfile.TemporaryDirectory(prefix="wor229_full76_") as temporary:
        scratch = Path(temporary)
        for archive in archives:
            new_runs, record = summarize(archive, script, scratch)
            runs.extend(new_runs)
            jobs.append(record)
    columns = ["job", "nodes", "variant"] + [key for key in runs[0] if key not in {"job", "nodes", "variant"}]
    write_csv(args.output_dir / "full76_runs.csv",
              [{key: row.get(key, "") for key in columns} for row in runs])
    write_csv(args.output_dir / "full76_jobs.csv", jobs)
    grouped = {}
    for row in runs:
        grouped.setdefault((int(row["nodes"]), row["variant"]), []).append(row)
    summary = []
    for (nodes, variant), members in sorted(grouped.items()):
        times = [float(row["wall_seconds_per_step"]) for row in members]
        fld = [float(row["fld_solve_seconds"]) / int(row["timed_steps"]) for row in members]
        base = mean(float(row["wall_seconds_per_step"])
                    for row in grouped[(1, variant)])
        summary.append({"nodes": nodes, "ranks": 76 * nodes, "variant": variant,
                        "runs": len(members), "mean_seconds_per_step": mean(times),
                        "median_seconds_per_step": median(times),
                        "stdev_seconds_per_step": stdev(times) if len(times) > 1 else "",
                        "min_seconds_per_step": min(times), "max_seconds_per_step": max(times),
                        "mean_fld_solve_seconds_per_step": mean(fld),
                        "weak_efficiency_vs_n1_mean": base / mean(times)})
    write_csv(args.output_dir / "full76_summary.csv", summary)
    print("Summarized {} full76 jobs, {:.4f} node-hours".format(
        len(jobs), sum(row["node_hours"] for row in jobs)))


if __name__ == "__main__":
    main()
