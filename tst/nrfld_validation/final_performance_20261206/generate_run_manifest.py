#!/usr/bin/env python3
"""Index exact per-run input overrides and provenance for the paper handoff."""
import csv
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
remote = Path("/work/mizutaniks/fld_final_perf_20261206")
source_commit = "c1601bde19c4589ff4ab406f324e75686f24ef56"
src_tree = "6c12005803535e0e57a4dd1e751db847fed7482f"
input_sha = hashlib.sha256((here / "athinput.weak64").read_bytes()).hexdigest()
binary_sha = {}
for variant in ("hd", "mhd", "mhd_fld"):
    binary_sha[variant] = (here / "build_configs" / f"{variant}.sha256").read_text().split()[0]


def record(row, kind, overrides):
    variant = row["variant"]
    job_id = row["job_id"]
    ranks = int(row["ranks"])
    rep = int(row["repeat"])
    nodes = int(row["nodes"]) if kind == "weak" else 1
    name = (f"{variant}_r{rep}" if kind == "weak"
            else f"{variant}_p{ranks}_r{rep}")
    job_dir = (f"weak_n{nodes}_{job_id}" if kind == "weak"
               else f"matched_ideal_{job_id}")
    return dict(kind=kind, job_id=job_id, nodes_active=nodes,
                ranks=ranks, repeat=rep, variant=variant, status=row["status"],
                source_commit=source_commit, src_tree=src_tree,
                input_file="athinput.weak64", input_sha256=input_sha,
                input_overrides=overrides, binary_sha256=binary_sha[variant],
                build_configuration=f"build_configs/{variant}.config.txt",
                slurm_job_script=("run_weak.sbatch" if kind == "weak"
                                  else "run_matched_ideal.sbatch"),
                partition="M-test-a", mpi="srun --mpi=pmi2 --cpu-bind=cores",
                remote_run_directory=str(remote / job_dir / name),
                raw_log_archive=f"raw_{job_dir}.tar.gz")


records = []
with (here / "figure11_runs.csv").open(newline="") as f:
    for row in csv.DictReader(f):
        n = int(row["nodes"])
        records.append(record(row, "weak", {
            "mesh/nx1": 448, "mesh/nx2": 256, "mesh/nx3": 256*n,
            "mesh/x1max": 7, "mesh/x2max": 4, "mesh/x3max": 4*n,
            "time/nlim": 31, "time/tlim": 1e99,
            "problem/dt": 1e-4, "performance/enabled": True,
            "performance/warmup": 1, "output1/dcycle": 1000000,
            "output2/dcycle": 1000000}))
with (here / "table1_ideal_runs.csv").open(newline="") as f:
    for row in csv.DictReader(f):
        size = 64 if int(row["ranks"]) == 1 else 128
        length = 1 if int(row["ranks"]) == 1 else 2
        records.append(record(row, "matched_ideal", {
            "mesh/nx1": size, "mesh/nx2": size, "mesh/nx3": size,
            "mesh/x1max": length, "mesh/x2max": length,
            "mesh/x3max": length, "time/nlim": 16,
            "time/tlim": 1e99, "problem/dt": 1e-4,
            "performance/enabled": True, "performance/warmup": 1,
            "output1/dcycle": 1000000, "output2/dcycle": 1000000}))
(here / "run_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
print(f"Indexed {len(records)} runs; input SHA-256 {input_sha}")
