#!/usr/bin/env python3
"""Summarize completed fixed-source HD/MHD/FLD sets without dropping slow runs."""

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
VARIANTS = ("hd", "mhd", "mhd_fld")
SHA = (
    "36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012",
    "44d6528d984b993efe80e7c66b116e8e81d93082a87daff5aee9141700544a4b",
    "7866b0b3c4dc788438ec6903b937c12eea2d9b99f5c3a9bec9644c61e2445259",
    "fc1a91daf9c51b7870030a79f62fd6e2dbf50a0cb5df558a654aa7a404bd7121",
)
CELLS_PER_RANK = 64**3


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def text_member(tar, name):
    try:
        member = tar.getmember(name)
    except KeyError as error:
        raise ValueError(f"missing member: {name}") from error
    if not member.isfile():
        raise ValueError(f"not a regular file: {name}")
    return tar.extractfile(member).read().decode()


def quartiles(values):
    values = sorted(values)
    q1, _, q3 = quantiles(values, n=4, method="inclusive")
    return median(values), q1, q3


def main():
    submitted = read_csv(HERE / "results/trio64_repeat_submit_20261213.csv")
    if len({row["job"] for row in submitted}) != len(submitted):
        raise ValueError("duplicate submitted job ID")
    by_sweep = defaultdict(dict)
    for row in submitted:
        sweep, nodes = int(row["sweep"]), int(row["nodes"])
        if nodes not in NODES or nodes in by_sweep[sweep]:
            raise ValueError(f"invalid sweep entry: {row}")
        by_sweep[sweep][nodes] = row["job"]
    if any(set(by_sweep[sweep]) != set(NODES) for sweep in range(1, 17)):
        raise ValueError("the 16 planned sweeps each need all seven node sizes")

    # Match the recorded software environment to the first original full-set receipt.
    baseline_archive = RAW / "series64_n1_1881756_receipt.tar.gz"
    with tarfile.open(baseline_archive, "r:gz") as tar:
        baseline_root = "series64_n1_0:1881756.sqd"
        environment = {name: text_member(tar, f"{baseline_root}/{name}")
                       for name in ("modules.txt", "compiler.txt", "mpi_wrapper.txt")}

    old = []
    for row in read_csv(OUT / "series64_rank0_runs.csv"):
        nodes = int(row["nodes"])
        variant = row["variant"]
        seconds = float(row["wall_seconds_per_step"])
        old.append(dict(
            period="original_20261211", sweep=0, job=row["job"], nodes=nodes,
            ranks=64 * nodes, variant=variant, timed_steps=int(row["timed_steps"]),
            seconds_per_step=seconds,
            throughput_mzone_s_rank=CELLS_PER_RANK / seconds / 1e6,
            rank0_rss_kb=int(row["rank0_rss_kb"]),
            explicit_integrator_seconds_per_step=float(row["explicit_integrator_seconds"]) / 90,
            fld_solve_seconds_per_step=float(row["fld_solve_seconds"]) / 90,
            max_newton_iterations=int(row["max_newton_iterations"]),
            fgmres_calls=int(row["fgmres_calls"]),
            max_fgmres_true_relative_residual=row["max_fgmres_true_relative_residual"],
        ))
    if len(old) != 4 * len(NODES) * len(VARIANTS):
        raise ValueError("expected 84 original full-set variant runs")

    new = []
    jobs = []
    failures = []
    for sweep, members in sorted(by_sweep.items()):
        archives = {nodes: RAW / f"trio64_n{nodes}_{job.split('.')[0]}_receipt.tar.gz"
                    for nodes, job in members.items()}
        for nodes in sorted(members):
            archive = archives[nodes]
            if not archive.exists():
                continue
            root = f"trio64_n{nodes}_0:{members[nodes]}"
            with tarfile.open(archive, "r:gz") as tar:
                if any(Path(m.name).is_absolute() or ".." in Path(m.name).parts or
                       m.issym() or m.islnk() for m in tar.getmembers()):
                    raise ValueError(f"unsafe archive: {archive}")
                status = text_member(tar, f"{root}/complete.txt").strip()
                hashes = text_member(tar, f"{root}/input_binary.sha256")
                if not all(sha in hashes for sha in SHA):
                    raise ValueError(f"binary/input mismatch: {archive}")
                for name, baseline in environment.items():
                    if text_member(tar, f"{root}/{name}") != baseline:
                        raise ValueError(f"software environment mismatch: {archive}: {name}")
                if status != "PASS":
                    failed_variant = re.fullmatch(r"FAIL variant=(hd|mhd|mhd_fld) status=\d+", status)
                    if not failed_variant:
                        raise ValueError(f"unknown completion status: {archive}: {status}")
                    start = text_member(tar, f"{root}/start.txt").strip()
                    end = text_member(tar, f"{root}/{failed_variant.group(1)}/end.txt").strip()
                    elapsed = (datetime.fromisoformat(end.replace(",", ".")) -
                               datetime.fromisoformat(start.replace(",", "."))).total_seconds()
                    failures.append(dict(sweep=sweep, job=root, nodes=nodes, status=status,
                                         start_local=start, end_local=end,
                                         elapsed_seconds=elapsed,
                                         node_hours=nodes * elapsed / 3600,
                                         archive=archive.name))
                    continue
                manifest = text_member(tar, f"{root}/archive_manifest.txt")
                for variant in VARIANTS:
                    for key in ("placement_files", "performance_files", "resource_files"):
                        if f"{variant} {key}={64 * nodes}\n" not in manifest:
                            raise ValueError(f"missing rank records: {archive}: {variant} {key}")
                    run = f"{root}/{variant}"
                    metric = json.loads(text_member(tar, f"{run}/performance_rank0.json"))
                    steps = len(metric["steps"])
                    stdout = text_member(tar, f"{run}/stdout.log")
                    if steps != 90 or "Terminating on cycle limit" not in stdout:
                        raise ValueError(f"invalid timing: {archive}: {variant}")
                    seconds = metric["wall_seconds"] / steps
                    rss = re.search(r"maxrss_kb=(\d+)", text_member(tar, f"{run}/resources_0.txt"))
                    if not rss:
                        raise ValueError(f"missing rank 0 memory: {archive}: {variant}")
                    solves = re.findall(
                        r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([\d.eE+-]+)",
                        stdout,
                    )
                    new.append(dict(
                        period="repeat_20261213", sweep=sweep, job=root, nodes=nodes,
                        ranks=64 * nodes, variant=variant, timed_steps=steps,
                        seconds_per_step=seconds,
                        throughput_mzone_s_rank=CELLS_PER_RANK / seconds / 1e6,
                        rank0_rss_kb=int(rss.group(1)),
                        explicit_integrator_seconds_per_step=metric["seconds"].get("explicit_integrator", 0) / 90,
                        fld_solve_seconds_per_step=metric["seconds"].get("fld_solve", 0) / 90,
                        max_newton_iterations=max(step["newton_iterations"] for step in metric["steps"]),
                        fgmres_calls=len(solves),
                        max_fgmres_true_relative_residual=max(
                            (float(residual) for _, residual in solves), default=""),
                    ))
                start = text_member(tar, f"{root}/start.txt").strip()
                end = text_member(tar, f"{root}/end.txt").strip()
                elapsed = (datetime.fromisoformat(end.replace(",", ".")) -
                           datetime.fromisoformat(start.replace(",", "."))).total_seconds()
                jobs.append(dict(sweep=sweep, job=root, nodes=nodes,
                                 ranks=64 * nodes, start_local=start, end_local=end,
                                 elapsed_seconds=elapsed, node_hours=nodes * elapsed / 3600,
                                 archive=archive.name))
    if not new:
        raise ValueError("no complete new jobs yet")
    grouped = defaultdict(list)
    for row in old + new:
        grouped[int(row["nodes"]), row["variant"]].append(row)
    summary = []
    for variant in VARIANTS:
        baseline = median([float(r["seconds_per_step"]) for r in grouped[1, variant]])
        for nodes in NODES:
            group = grouped[nodes, variant]
            new_count = sum(r["period"] == "repeat_20261213" for r in group)
            if new_count < 1:
                raise ValueError(f"no new repetition: {variant} {nodes}")
            times = [float(r["seconds_per_step"]) for r in group]
            rates = [float(r["throughput_mzone_s_rank"]) for r in group]
            t, t_q1, t_q3 = quartiles(times)
            rate, rate_q1, rate_q3 = quartiles(rates)
            summary.append(dict(
                nodes=nodes, ranks=64 * nodes, variant=variant,
                original_runs=4, new_sweeps=new_count, runs=len(group),
                median_seconds_per_step=t, q1_seconds_per_step=t_q1,
                q3_seconds_per_step=t_q3, min_seconds_per_step=min(times),
                max_seconds_per_step=max(times),
                median_throughput_mzone_s_rank=rate,
                q1_throughput_mzone_s_rank=rate_q1,
                q3_throughput_mzone_s_rank=rate_q3,
                median_throughput_mzone_s_node=64 * rate,
                q1_throughput_mzone_s_node=64 * rate_q1,
                q3_throughput_mzone_s_node=64 * rate_q3,
                median_throughput_mzone_s_global=64 * nodes * rate,
                q1_throughput_mzone_s_global=64 * nodes * rate_q1,
                q3_throughput_mzone_s_global=64 * nodes * rate_q3,
                median_weak_efficiency_percent=100 * baseline / t,
                q1_weak_efficiency_percent=100 * baseline / t_q3,
                q3_weak_efficiency_percent=100 * baseline / t_q1,
                old_median_seconds_per_step=median(
                    float(r["seconds_per_step"]) for r in group
                    if r["period"] == "original_20261211"),
                new_median_seconds_per_step=median(
                    float(r["seconds_per_step"]) for r in group
                    if r["period"] == "repeat_20261213"),
            ))
    write_csv("trio64_new_runs.csv", new)
    write_csv("trio64_combined_runs.csv", old + new)
    write_csv("trio64_combined_median_iqr.csv", summary)
    write_csv("trio64_jobs.csv", jobs)
    if failures:
        write_csv("trio64_failures.csv", failures)
    print(f"{len(jobs)} complete new jobs, {len(failures)} failed jobs, "
          f"{sum(row['node_hours'] for row in jobs):.4f} complete node-hours, "
          f"{sum(row['node_hours'] for row in failures):.4f} failed node-hours")


if __name__ == "__main__":
    main()
