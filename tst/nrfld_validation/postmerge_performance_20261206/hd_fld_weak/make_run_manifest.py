#!/usr/bin/env python3
"""Map each validated HD+FLD window to its fixed inputs and raw record."""
import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent
jobs = {1: 357194, 5: 357195, 10: 357196, 20: 357197}
source_commit = "54494e9ee31c8abf87e2a7b9429748516383dd5d"
src_tree = "62db17d416cd7f2e733b134d95f939a7c33746cf"
input_sha = "36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012"
binary_sha = "413771165508436676e9247e115426de45ed918ed22e3f85443a78a90ca04a5c"
rows = list(csv.DictReader((here / "hd_fld_runs.csv").open()))
if len(rows) != 12 or any(row["status"] != "valid" for row in rows):
    raise SystemExit("require 12 validated production windows")
manifest = []
for row in rows:
    nodes = int(row["nodes"])
    job_id = jobs[nodes]
    if int(row["job_id"]) != job_id:
        raise SystemExit("unexpected job id")
    manifest.append(dict(
        source_commit=source_commit, src_tree=src_tree,
        input_path="../athinput.weak64", input_sha256=input_sha,
        binary_sha256=binary_sha,
        build_config_archive="raw_build_pilot_357192.tar.gz",
        nodes=nodes, ranks=nodes*112, repeat=int(row["repeat"]),
        job_id=job_id, run_path=f"weak_n{nodes}_{job_id}/hd_fld_r{row['repeat']}",
        archive=f"raw_weak_n{nodes}_{job_id}.tar.gz",
        slurm_script="run_hd_fld_weak.sbatch",
        mesh_nx=[448, 256, 256*nodes],
        domain_lengths=[7, 4, 4*nodes],
        cells_per_rank=64**3, fixed_dt=1e-4,
        timed_steps=30, warmup_steps=1,
        linear_solver="native FGMRES+MG", true_linear_target=1e-8,
        nonlinear_target=1e-8,
        status=row["status"], seconds_per_step=float(row["seconds_per_step"]),
        peak_rss_mib_rank=float(row["peak_rss_mib_rank"])))
(here / "run_manifest_hd_fld.json").write_text(json.dumps(manifest, indent=2) + "\n")
