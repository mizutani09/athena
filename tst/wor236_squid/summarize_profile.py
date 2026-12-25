#!/usr/bin/env python3
"""Aggregate rank-local benchmark-only timers without mixing nested times."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import median

COMPONENTS = (
    ("Newton outside linear driver", "fld_minus_driver", "Newton残差・係数生成、線探索、状態更新など"),
    ("Linear driver outside FGMRES", "driver_minus_fgmres", "MG準備・後処理、補正境界同期など"),
    ("MG preconditioner", "preconditioner", "FGMRESからのMG適用。通信を含む"),
    ("Schur matvec", "matvec", "FGMRESからの作用素適用。halo通信を含む"),
    ("FGMRES global reductions", "reduction", "SchurVectorOps内のMPI_Allreduceのみ"),
    ("FGMRES remaining", "fgmres_rest", "直交化の局所演算・ベクトル演算・workspaceなど"),
)

def write_csv(path, rows):
    if not rows:
        raise ValueError("no completed profile runs")
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in sorted(args.root.glob("run_*/*_profile_*")):
        try:
            rank_files = sorted(run.glob("wor236_profile_rank*.json"))
            perf_files = sorted(run.glob("performance_rank*.json"))
            if len(rank_files) != 64 or len(perf_files) != 64:
                continue
            profiles = {j["rank"]: j for f in rank_files for j in [json.loads(f.read_text())]}
            perfs = {j["rank"]: j for f in perf_files for j in [json.loads(f.read_text())]}
            for rank in range(64):
                profile = profiles[rank]
                perf = perfs[rank]
                n = len(perf["steps"])
                if n not in (4, 30):
                    raise ValueError(f"unexpected timed steps {run}: {n}")
                sec = profile["seconds"]
                fld = perf["seconds"]["fld_solve"]
                driver = sec["linear_driver"]
                fgmres = sec["fgmres"]
                components = dict(
                    fld_minus_driver=fld-driver,
                    driver_minus_fgmres=driver-fgmres,
                    preconditioner=sec["preconditioner"],
                    matvec=sec["matvec"],
                    reduction=sec["reduction"],
                    fgmres_rest=fgmres-sec["preconditioner"]-sec["matvec"]-sec["reduction"],
                )
                if min(components.values()) < -0.01 or abs(sum(components.values())-fld)>1e-6:
                    raise ValueError(f"timing does not close: {run} rank {rank}: {components}")
                row = dict(job_id=run.parent.name.removeprefix("run_"), run=run.name,
                           rank=rank, timed_steps=n,
                           complete_step_s=perf["wall_seconds"]/n,
                           fld_solve_s=fld/n,
                           linear_driver_s=driver/n, fgmres_s=fgmres/n,
                           **{k+"_s": v/n for k,v in components.items()},
                           preconditioner_calls=profile["calls"]["preconditioner"],
                           matvec_calls=profile["calls"]["matvec"],
                           reduction_calls=profile["calls"]["reduction"])
                rows.append(row)
        except Exception as e:
            raise RuntimeError(str(run)) from e
    write_csv(args.output_dir/"profile_runs.csv", rows)
    ab_rows = []
    for run in sorted(args.root.glob("run_*/*_*")):
        timer = run/"performance_rank0.json"
        if not timer.exists():
            continue
        perf = json.loads(timer.read_text())
        solves = re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([^ ]+)",
                            (run/"stdout.log").read_text())
        digest = hashlib.sha256(json.dumps(solves).encode()).hexdigest()
        hashes = (run/"hashes.sha256").read_text().splitlines()
        n = len(perf["steps"])
        ab_rows.append(dict(job_id=run.parent.name.removeprefix("run_"),
                            run=run.name, variant=run.name.split("_")[1],
                            binary_sha256=hashes[0].split()[0], input_sha256=hashes[1].split()[0],
                            timed_steps=n, mpi_ranks=len(list(run.glob("performance_rank*.json"))),
                            complete_step_s=perf["wall_seconds"]/n,
                            fld_solve_s=perf["seconds"]["fld_solve"]/n,
                            linear_solves=len(solves),
                            linear_sequence_sha256=digest,
                            newton_steps_sha256=hashlib.sha256(
                                json.dumps(perf["steps"],sort_keys=True).encode()).hexdigest(),
                            exit_code=(run/"exit_code.txt").read_text().strip()))
    write_csv(args.output_dir/"profile_ab.csv", ab_rows)
    full_rank0 = [r for r in rows if r["rank"] == 0 and r["timed_steps"] == 30]
    if not full_rank0:
        print("No full runs yet; profile_runs.csv contains pilot only")
        return
    fld = median(r["fld_solve_s"] for r in full_rank0)
    summary = [dict(component=name, seconds_per_step=median(r[key+"_s"] for r in full_rank0),
                    share_of_fld=median(r[key+"_s"] for r in full_rank0)/fld,
                    min_s=min(r[key+"_s"] for r in full_rank0),
                    max_s=max(r[key+"_s"] for r in full_rank0),
                    n=len(full_rank0), definition=description)
               for name,key,description in COMPONENTS]
    write_csv(args.output_dir/"profile_summary.csv", summary)
    full_all = [r for r in rows if r["timed_steps"] == 30]
    spread = [dict(component=name,
                   rank0_median_s=median(r[key+"_s"] for r in full_rank0),
                   all_rank_median_s=median(r[key+"_s"] for r in full_all),
                   all_rank_min_s=min(r[key+"_s"] for r in full_all),
                   all_rank_max_s=max(r[key+"_s"] for r in full_all),
                   rank_samples=len(full_all)) for name,key,_ in COMPONENTS]
    write_csv(args.output_dir/"profile_rank_spread.csv", spread)
    print(f"{len(full_rank0)} full runs; median rank0 FLD solve {fld:.6f} s/step")

if __name__ == "__main__":
    main()
