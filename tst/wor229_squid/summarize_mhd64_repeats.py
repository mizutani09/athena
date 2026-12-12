#!/usr/bin/env python3
"""Combine original and 2026-12-12 MHD-only SQUID 64-rank repeats."""

import csv
import json
import re
import tarfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median, quantiles


HERE = Path(__file__).resolve().parent
RAW = HERE / "results/raw"
OUT = HERE / "results/aggregate"
NODES = (1, 2, 4, 8, 16, 32, 64)
INPUT_SHA = "36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012"
BINARY_SHA = "7866b0b3c4dc788438ec6903b937c12eea2d9b99f5c3a9bec9644c61e2445259"
CELLS_PER_RANK = 64**3


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def quartiles(values):
    values = sorted(values)
    q1, _, q3 = quantiles(values, n=4, method="inclusive")
    return median(values), q1, q3


def data_member(tar, name):
    try:
        member = tar.getmember(name)
    except KeyError as error:
        raise ValueError(f"missing {name} in archive") from error
    if not member.isfile():
        raise ValueError(f"not a regular file: {name}")
    return tar.extractfile(member).read().decode()


def main():
    submit = read_csv(HERE / "results/mhd64_repeat_submit_20261212.csv")
    if len(submit) != 28 or len({row["job"] for row in submit}) != 28:
        raise ValueError("expected 28 distinct submitted MHD-only jobs")
    original_jobs = {row["job"]: row for row in read_csv(OUT / "series64_jobs.csv")}
    original = []
    for row in read_csv(OUT / "series64_rank0_runs.csv"):
        if row["variant"] != "mhd":
            continue
        nodes = int(row["nodes"])
        seconds = float(row["wall_seconds_per_step"])
        original.append(dict(
            period="original_20261211", job=row["job"], nodes=nodes,
            ranks=64 * nodes, timed_steps=int(row["timed_steps"]),
            seconds_per_step=seconds,
            throughput_mzone_s_rank=CELLS_PER_RANK / seconds / 1e6,
            rank0_rss_kb=int(row["rank0_rss_kb"]),
            start_local=original_jobs[row["job"]]["start_local"],
        ))
    if len(original) != 28:
        raise ValueError(f"expected 28 original MHD runs, got {len(original)}")

    added = []
    jobs = []
    for item in submit:
        nodes = int(item["nodes"])
        jobid = item["job"].split(".")[0]
        name = f"mhd64_repeat_n{nodes}_{jobid}_receipt.tar.gz"
        archive = RAW / name
        if not archive.exists():
            raise ValueError(f"missing receipt: {archive}")
        root = f"mhd64_repeat_n{nodes}_0:{item['job']}"
        with tarfile.open(archive, "r:gz") as tar:
            if any(Path(m.name).is_absolute() or ".." in Path(m.name).parts or
                   m.issym() or m.islnk() for m in tar.getmembers()):
                raise ValueError(f"unsafe archive {archive}")
            if data_member(tar, f"{root}/complete.txt").strip() != "PASS":
                raise ValueError(f"incomplete run: {archive}")
            counts = data_member(tar, f"{root}/counts.txt").strip()
            if counts != f"placed={64 * nodes} performance={64 * nodes}":
                raise ValueError(f"wrong rank count: {archive}: {counts}")
            manifest = data_member(tar, f"{root}/archive_manifest.txt")
            for key in ("placement_files", "performance_files", "resource_files"):
                if f"{key}={64 * nodes}\n" not in manifest:
                    raise ValueError(f"missing rank files: {archive}: {key}")
            hashes = data_member(tar, f"{root}/input_binary.sha256")
            if INPUT_SHA not in hashes or BINARY_SHA not in hashes:
                raise ValueError(f"binary/input mismatch: {archive}")
            metric = json.loads(data_member(tar, f"{root}/performance_rank0.json"))
            steps = len(metric["steps"])
            stdout = data_member(tar, f"{root}/stdout.log")
            if steps != 90 or "Terminating on cycle limit" not in stdout:
                raise ValueError(f"invalid timing window: {archive}")
            seconds = metric["wall_seconds"] / steps
            resource = data_member(tar, f"{root}/resources_0.txt")
            rss_match = re.search(r"maxrss_kb=(\d+)", resource)
            if not rss_match:
                raise ValueError(f"no rank 0 memory: {archive}")
            start = data_member(tar, f"{root}/start.txt").strip()
            end = data_member(tar, f"{root}/end.txt").strip()
            elapsed = (datetime.fromisoformat(end.replace(",", ".")) -
                       datetime.fromisoformat(start.replace(",", "."))).total_seconds()
            added.append(dict(
                period="repeat_20261212", job=root, nodes=nodes,
                ranks=64 * nodes, timed_steps=steps, seconds_per_step=seconds,
                throughput_mzone_s_rank=CELLS_PER_RANK / seconds / 1e6,
                rank0_rss_kb=int(rss_match.group(1)), start_local=start,
            ))
            jobs.append(dict(batch=int(item["batch"]), job=root, nodes=nodes,
                             ranks=64 * nodes, start_local=start, end_local=end,
                             elapsed_seconds=elapsed, node_hours=nodes * elapsed / 3600,
                             archive=name))
    if len(added) != 28:
        raise ValueError(f"expected 28 extra runs, got {len(added)}")
    grouped = defaultdict(list)
    for row in original + added:
        grouped[int(row["nodes"])].append(row)
    baseline = median([float(r["seconds_per_step"]) for r in grouped[1]])
    summary = []
    period_summary = []
    for nodes in NODES:
        group = grouped[nodes]
        if len(group) != 8 or sum(r["period"] == "original_20261211" for r in group) != 4:
            raise ValueError(f"expected four original plus four new runs at {nodes} nodes")
        times = [float(r["seconds_per_step"]) for r in group]
        rates = [float(r["throughput_mzone_s_rank"]) for r in group]
        center, q1, q3 = quartiles(times)
        rate, rate_q1, rate_q3 = quartiles(rates)
        old = median([float(r["seconds_per_step"]) for r in group
                      if r["period"] == "original_20261211"])
        new = median([float(r["seconds_per_step"]) for r in group
                      if r["period"] == "repeat_20261212"])
        for period in ("original_20261211", "repeat_20261212"):
            members = [r for r in group if r["period"] == period]
            period_times = [float(r["seconds_per_step"]) for r in members]
            period_rates = [float(r["throughput_mzone_s_rank"]) for r in members]
            period_center, period_q1, period_q3 = quartiles(period_times)
            period_rate_center, period_rate_q1, period_rate_q3 = quartiles(period_rates)
            period_summary.append(dict(
                period=period, nodes=nodes, ranks=64 * nodes, runs=4,
                median_seconds_per_step=period_center,
                q1_seconds_per_step=period_q1, q3_seconds_per_step=period_q3,
                median_throughput_mzone_s_rank=period_rate_center,
                q1_throughput_mzone_s_rank=period_rate_q1,
                q3_throughput_mzone_s_rank=period_rate_q3,
            ))
        summary.append(dict(
            nodes=nodes, ranks=64 * nodes, runs=8,
            old_runs=4, new_runs=4,
            median_seconds_per_step=center, q1_seconds_per_step=q1,
            q3_seconds_per_step=q3, min_seconds_per_step=min(times),
            max_seconds_per_step=max(times),
            median_throughput_mzone_s_rank=rate,
            q1_throughput_mzone_s_rank=rate_q1,
            q3_throughput_mzone_s_rank=rate_q3,
            median_weak_efficiency_percent=100 * baseline / center,
            q1_weak_efficiency_percent=100 * baseline / q3,
            q3_weak_efficiency_percent=100 * baseline / q1,
            old_median_seconds_per_step=old,
            new_median_seconds_per_step=new,
        ))
    write_csv("mhd64_repeat_new_runs.csv", added)
    write_csv("mhd64_combined_runs.csv", original + added)
    write_csv("mhd64_combined_median_iqr.csv", summary)
    write_csv("mhd64_period_median_iqr.csv", period_summary)
    write_csv("mhd64_repeat_jobs.csv", jobs)
    print(f"{len(jobs)} new allocations, {sum(r['node_hours'] for r in jobs):.4f} measured node-hours")


if __name__ == "__main__":
    main()
