#!/usr/bin/env python3
"""Index raw run directories and solver outcomes for reproducibility."""
import csv
import hashlib
import json
import re
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUNS=Path("/home/kosuke/simulation/wor240_runs_20261229")
rows=[]
for directory in sorted(RUNS.iterdir()):
    manifest,status=directory/"manifest.json",directory/"status.json"
    if not (manifest.exists() and status.exists()):continue
    m=json.loads(manifest.read_text())
    s=json.loads(status.read_text())
    executable=Path(m["command"][m["command"].index("-n")+2])
    binary_hash=m.get("binary_sha256")
    if binary_hash is None and executable.exists():
        binary_hash=hashlib.sha256(executable.read_bytes()).hexdigest()
    log=(directory/"run.log").read_text(errors="replace")
    nr=re.findall(r"\[NR\] status=([^ ]+)",log)
    linear=[float(v) for v in re.findall(
        r"\[LINEAR_FGMRES\].*?relative_residual=([0-9.eE+-]+)",log)]
    rows.append(dict(tag=directory.name,ok=int(s["ok"]),returncode=s["returncode"],
        rank=m["rank"],meshblock=m["meshblock"],
        meshblock_x1=m.get("meshblock_x1",m["meshblock"]),scheme=m["scheme"],
        base_source_commit=m.get("base_source_commit",
            "54494e9ee31c8abf87e2a7b9429748516383dd5d"),
        binary_sha256=binary_hash or "",provenance_inferred=int("binary_sha256" not in m),
        input=m["command"][m["command"].index("-i")+1],
        input_base_sha256=hashlib.sha256((directory/"input.base").read_bytes()).hexdigest()
        if (directory/"input.base").exists() else "",
        overrides=json.dumps(m["overrides"],sort_keys=True,separators=(",",":")),
        environment_overrides=json.dumps(m.get("environment_overrides",{}),sort_keys=True),
        completed_time_limit=int("Terminating on time limit" in log),
        completed_cycle_limit=int("Terminating on cycle limit" in log),
        nr_converged=nr.count("converged"),
        nr_stagnation=nr.count("stagnation"),
        nr_backward_retry=nr.count("accepted_backward_retry"),
        fgmres_solve_count=len(linear),
        fgmres_max_true_relative_residual=max(linear) if linear else "",
        elapsed_s=s["elapsed_s"],
        peak_rank_total_rss_kib=s.get("peak_rank_total_rss_kib",""),
        raw_directory=str(directory)))
if rows:
    path=HERE/"results"/"run_manifest.csv"
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(path,len(rows))
