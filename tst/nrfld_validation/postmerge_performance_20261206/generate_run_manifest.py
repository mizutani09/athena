#!/usr/bin/env python3
"""Index exact per-run input overrides and provenance for the paper handoff."""
import csv
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
analysis = here / "analysis"
remote = Path("/work/mizutaniks/fld_postmerge_perf_20261206")
source_commit = "54494e9ee31c8abf87e2a7b9429748516383dd5d"
src_tree = "62db17d416cd7f2e733b134d95f939a7c33746cf"
source_inventory_sha = hashlib.sha256((here / "src.sha256").read_bytes()).hexdigest()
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
                source_inventory_sha256=source_inventory_sha,
                input_file="athinput.weak64", input_sha256=input_sha,
                input_overrides=overrides, binary_sha256=binary_sha[variant],
                build_configuration=f"build_configs/{variant}.config.txt",
                slurm_job_script=("run_weak.sbatch" if kind == "weak"
                                  else "run_matched_ideal.sbatch"),
                partition="M-test-a", mpi="srun --mpi=pmi2 --cpu-bind=cores",
                remote_run_directory=str(remote / job_dir / name),
                raw_log_archive=f"analysis/raw_{job_dir}.tar.gz")


records = []
with (analysis / "figure11_runs.csv").open(newline="") as f:
    for row in csv.DictReader(f):
        n = int(row["nodes"])
        records.append(record(row, "weak", {
            "mesh/nx1": 448, "mesh/nx2": 256, "mesh/nx3": 256*n,
            "mesh/x1max": 7, "mesh/x2max": 4, "mesh/x3max": 4*n,
            "time/nlim": 31, "time/tlim": 1e99,
            "problem/dt": 1e-4, "performance/enabled": True,
            "performance/warmup": 1, "output1/dcycle": 1000000,
            "output2/dcycle": -1}))
with (analysis / "table1_ideal_runs.csv").open(newline="") as f:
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
table_csv = analysis / "table1_table_runs.csv"
if table_csv.exists():
    table_input = here / "table_overlay" / "athinput.nrfld_performance_table_64"
    table_pgen = here / "table_overlay" / "nrfld_performance_table.cpp"
    table_input_sha = hashlib.sha256(table_input.read_bytes()).hexdigest()
    table_pgen_sha = hashlib.sha256(table_pgen.read_bytes()).hexdigest()
    table_binary_sha = {v: (here / "build_configs" /
        f"table_overlay_{v}.sha256").read_text().split()[0]
        for v in ("mhd", "mhd_fld")}
    table_assets = {
        "material_eos_sha256": "742a3456923d4c7056c3705accbcc793af3e0c79408a2f597a0cd9271b13ba43",
        "opacity_table_sha256": "6c42445452bca6aeca1253f31ab049b2ff107dea3601f946b4c61c93db022f94",
    }
    with table_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            size = 64 if int(row["ranks"]) == 1 else 128
            length = 1 if size == 64 else 2
            job_id = row["job_id"]
            name = f"{row['variant']}_p{row['ranks']}_r{row['repeat']}"
            records.append(dict(kind="matched_table_overlay", job_id=job_id,
                nodes_active=1, ranks=int(row["ranks"]),
                repeat=int(row["repeat"]), variant=row["variant"],
                status=row["status"], source_commit=source_commit,
                src_tree=src_tree,
                source_inventory_sha256=source_inventory_sha,
                overlay_pgen_sha256=table_pgen_sha,
                overlay_pgen_source_commit="bb908fa7a94ba041e71872a27f9c908456725c77",
                input_file=str(table_input.relative_to(here)),
                input_sha256=table_input_sha, table_assets=table_assets,
                input_overrides={"mesh/nx1": size, "mesh/nx2": size,
                    "mesh/nx3": size, "mesh/x1max": length,
                    "mesh/x2max": length, "mesh/x3max": length,
                    "time/nlim": 16, "time/tlim": 1e99,
                    "time/ncycle_out": 1000000,
                    "time/cfl_number": 0.3, "problem/dt": 1e-5,
                    "hydro/eos_file_name": str(Path(
                        "/work/mizutaniks/wor183/paper64_build/source_nr/data/eos/"
                        "protostellar_tomida2015_material.tab")),
                    "fld/opacity_table_file": str(Path(
                        "/work/mizutaniks/wor183/paper64_build/source_nr/data/opacity/"
                        "protostellar_semenov2003_nrm_c_a.h5")),
                    "problem/opacity_mode": "table",
                    "performance/enabled": True, "performance/warmup": 1,
                    "output1/dcycle": 1000000, "output2/dcycle": 1000000,
                    "output3/dcycle": 1000000, "output3/variable": "prim"},
                binary_sha256=table_binary_sha[row["variant"]],
                build_configuration=f"build_configs/table_overlay_{row['variant']}.config.txt",
                slurm_job_script="run_matched_table_overlay.sbatch",
                partition="M-test-a", mpi="srun --mpi=pmi2 --cpu-bind=cores",
                remote_run_directory=str(remote / "table_overlay" /
                    f"matched_table_{job_id}" / name),
                raw_log_archive=("analysis/raw_table_overlay_"
                    f"357006_{job_id}.tar.gz")))
(here / "run_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
print(f"Indexed {len(records)} runs; input SHA-256 {input_sha}")
