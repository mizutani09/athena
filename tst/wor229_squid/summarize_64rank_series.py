#!/usr/bin/env python3
"""Summarize 64-rank/node, 64^3-cell/rank SQUID scaling archives."""
import csv
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
RAW = HERE / "results/raw"
OUT = HERE / "results/aggregate"


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    all_runs = []
    jobs = []
    for archive in sorted(RAW.glob("series64_n*_raw.tar.gz")):
        match = re.fullmatch(r"series64_n(\d+)_(\d+)_raw\.tar\.gz", archive.name)
        if not match:
            continue
        nodes = int(match.group(1))
        jobid = match.group(2)
        with tempfile.TemporaryDirectory(prefix="wor229_series64_") as temp:
            root = Path(temp)
            with tarfile.open(archive) as tar:
                members = tar.getmembers()
                if any(Path(x.name).is_absolute() or ".." in Path(x.name).parts or
                       x.issym() or x.islnk() for x in members):
                    raise ValueError(f"unsafe archive {archive}")
                names = {Path(x.name).parts[0] for x in members}
                expected = f"series64_n{nodes}_0:{jobid}.sqd"
                if names != {expected}:
                    raise ValueError(f"unexpected root {names}")
                tar.extractall(root)
            job = root / expected
            if (job / "complete.txt").read_text().strip() != "PASS":
                raise ValueError(f"incomplete {expected}")
            result = subprocess.run([sys.executable, str(HERE / "summarize_runs.py"), expected],
                                    cwd=root, check=True, text=True, capture_output=True)
            runs = list(csv.DictReader(result.stdout.splitlines()))
            if {Path(r["run"]).name for r in runs} != {"hd", "mhd", "mhd_fld"}:
                raise ValueError(f"missing variant {expected}")
            hosts = None
            for row in runs:
                run = job / Path(row["run"]).name
                distribution = Counter(
                    re.search(r"^host=(\S+)", p.read_text(), re.M).group(1)
                    for p in run.glob("placement_*.txt")
                )
                if len(distribution) != nodes or set(distribution.values()) != {64}:
                    raise ValueError(f"bad placement {run}")
                if hosts is None:
                    hosts = ";".join(sorted(distribution))
                if int(row["ranks"]) != 64 * nodes or int(row["timed_steps"]) != 90 or row["success"] != "True":
                    raise ValueError(f"incomplete run {run}")
                row.update(job=expected, nodes=nodes, variant=run.name)
                all_runs.append(row)
            jobs.append(dict(job=expected, nodes=nodes, ranks=64 * nodes,
                             archive=archive.name, hosts=hosts,
                             start_local=(job / "start.txt").read_text().strip(),
                             end_local=(job / "end.txt").read_text().strip()))
    if not jobs:
        raise SystemExit("no completed 64-rank series archives")
    write_csv(OUT / "series64_runs.csv", all_runs)
    write_csv(OUT / "series64_jobs.csv", jobs)
    groups = defaultdict(list)
    for row in all_runs:
        groups[int(row["nodes"]), row["variant"]].append(row)
    summary = []
    for (nodes, variant), members in sorted(groups.items()):
        times = [float(r["wall_seconds_per_step"]) for r in members]
        base = [float(r["wall_seconds_per_step"]) for r in groups[1, variant]]
        summary.append(dict(nodes=nodes, ranks=64 * nodes, variant=variant,
                            runs=len(members), mean_seconds_per_step=mean(times),
                            median_seconds_per_step=median(times),
                            min_seconds_per_step=min(times), max_seconds_per_step=max(times),
                            weak_efficiency_vs_n1_mean=mean(base) / mean(times)))
    write_csv(OUT / "series64_summary.csv", summary)
    print(f"Summarized {len(jobs)} jobs")


if __name__ == "__main__":
    main()
