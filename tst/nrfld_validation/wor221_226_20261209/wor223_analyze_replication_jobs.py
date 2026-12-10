#!/usr/bin/env python3
"""Validate WOR-223 replication jobs, including completed runs in timed-out jobs.

Usage: wor223_analyze_replication_jobs.py EXTRACTED_REMOTE_ROOT
The 50/104-node extension is supplemental to, not a replacement for, adopted 1–20 nodes.
"""
import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1])
OUT = HERE / "wor223_replication_results"
OUT.mkdir(exist_ok=True)
STEPS = 90
NODES = (1, 50, 104)
VARIANTS = ("hd", "mhd", "mhd_fld")
# The reducer is submitted only after these allocations reach a terminal Slurm state.
TERMINAL_PARTIAL_JOB_IDS = {"361113", "361830", "362235", "362236", "362237", "362238"}
SOURCE_COMMIT = "54494e9ee31c8abf87e2a7b9429748516383dd5d"
SOURCE_TREE = "62db17d416cd7f2e733b134d95f939a7c33746cf"
EXPECTED = {
    "athinput.weak64": "36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012",
    "src.sha256": "f03df40db657fed5c1c31576dff7ca8cd599b38a562a1dce712726d62ac50424",
    "hd": "665b2b2ebbb1f11b6394e9c68b032b8835ce1d6180d465e5dee76fd693c9b086",
    "mhd": "e2a2b7a99e49dc3e864f90423dbea01216c09bc144869984da16036553fffab8",
    "mhd_fld": "f04f935016d68b3f579819dbb0da4b51caffb3600a39f37d4f9db95eb8e2b820",
}


def tags(line):
    return dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", line))


def solver_data(log):
    result = dict(newton_iterations=0, fgmres_iterations=0, mg_vcycles=0,
                  max_true_linear_residual=0., max_nonlinear_l2=0.,
                  max_nonlinear_max=0., backup_events=0,
                  special_linear_accepts=0, nr_calls=0, linear_calls=0)
    pending = []
    for line in log.splitlines():
        if line.startswith("[LINEAR_FGMRES] "):
            pending.append(tags(line))
        elif line.startswith("[NR] status="):
            t = tags(line)
            if "cycle" in t and 1 <= int(t["cycle"]) <= STEPS:
                if t["status"] != "converged":
                    raise ValueError(f"Newton {t['status']} on cycle {t['cycle']}")
                result["nr_calls"] += 1
                result["newton_iterations"] += int(t["iterations"])
                result["max_nonlinear_l2"] = max(result["max_nonlinear_l2"],
                                                  float(t["final_l2"]))
                result["max_nonlinear_max"] = max(result["max_nonlinear_max"],
                                                   float(t["final_max"]))
                for p in pending:
                    r, target = float(p["relative_residual"]), float(p["target"])
                    if not math.isfinite(r) or r > target:
                        raise ValueError("true linear residual above target")
                    if p.get("preconditioner") not in ("mg", "mg_vcycle"):
                        raise ValueError("wrong preconditioner")
                    it = int(p["iterations"])
                    result["linear_calls"] += 1
                    result["fgmres_iterations"] += it
                    result["mg_vcycles"] += it * int(p["mg_vcycles"])
                    result["max_true_linear_residual"] = max(
                        result["max_true_linear_residual"], r)
                    result["special_linear_accepts"] += int(any(
                        p.get(k) == "1" for k in ("precision_floor_accept",
                        "inexact_accept", "roundoff_accepted", "stagnation_stop",
                        "breakdown")))
            pending.clear()
        elif any(s in line for s in ("[NR_BACKWARD_RETRY]", "[NR_TANGENTIAL_FULL_RETRY]",
                                       "[NR_TANGENTIAL_DIRECTION_REJECTED]", "[NR_RELAXED]")):
            result["backup_events"] += 1
    if result["nr_calls"] != STEPS or result["linear_calls"] < STEPS:
        raise ValueError("missing Newton/linear records")
    return result


def validate(run, nodes, variant, rep, job_id):
    ranks = 112 * nodes
    row = dict(nodes=nodes, ranks=ranks, variant=variant, repeat=rep,
               job_id=job_id, status="invalid", reason="")
    try:
        if not (run / "end.txt").exists():
            raise ValueError("incomplete run")
        log = (run / "stdout.log").read_text(errors="replace")
        if "Terminating on cycle limit" not in log or "FATAL ERROR" in log:
            raise ValueError("abnormal termination")
        files = list(run.glob("performance_rank*.json"))
        rssfiles = list(run.glob("resources_rank*.txt"))
        if len(files) != ranks or len(rssfiles) != ranks:
            raise ValueError(f"rank records {len(files)}/{len(rssfiles)} != {ranks}")
        wall, rss, mean_wall, mean_implicit = 0., 0, 0., 0.
        for f in files:
            item = json.loads(f.read_text())
            steps = item["steps"]
            if len(steps) != STEPS or [s["cycle"] for s in steps] != list(range(1, STEPS+1)):
                raise ValueError("wrong timing window")
            if any(not math.isclose(s["dt"], 1e-4, rel_tol=1e-12)
                   or s["global_cells"] != ranks * 64**3 for s in steps):
                raise ValueError("dt/cells mismatch")
            if variant == "mhd_fld" and any(
                    s["newton_reason"] != "converged" or
                    max(s["newton_l2"], s["newton_max"]) > 1e-8 for s in steps):
                raise ValueError("nonlinear convergence failure")
            w = item["wall_seconds"]
            if not math.isfinite(w) or w <= 0:
                raise ValueError("invalid wall time")
            wall = max(wall, w)
            mean_wall += w / ranks
            mean_implicit += item["seconds"]["fld_solve"] / ranks
        for f in rssfiles:
            match = re.search(r"maxrss_kb=(\d+)", f.read_text())
            if not match:
                raise ValueError("missing maxrss")
            rss = max(rss, int(match.group(1)))
        solver = solver_data(log) if variant == "mhd_fld" else {}
        row.update(status="valid", reason="", seconds_per_step=wall/STEPS,
                   zone_updates_s_rank=64**3*STEPS/wall,
                   peak_rss_mib_rank=rss/1024,
                   implicit_fraction_rank_mean=mean_implicit/mean_wall,
                   **{k: solver.get(k, 0) for k in (
                       "newton_iterations", "fgmres_iterations", "mg_vcycles",
                       "max_true_linear_residual", "max_nonlinear_l2",
                       "max_nonlinear_max", "backup_events", "special_linear_accepts")})
    except Exception as exc:
        row["reason"] = str(exc)
    return row


rows = []
for nodes in NODES:
    for job in sorted(RAW.glob(f"wor223_weak_{STEPS}step_n{nodes}_*")):
        if not job.is_dir():
            continue
        protocol = dict(line.split("=", 1) for line in
                        (job / "protocol.txt").read_text().splitlines())
        if int(protocol["active_nodes"]) != nodes or int(protocol["timed_steps"]) != STEPS:
            raise ValueError(f"wrong protocol {job}")
        if not (job / "complete.txt").exists() and job.name.rsplit("_", 1)[-1] not in TERMINAL_PARTIAL_JOB_IDS:
            raise ValueError(f"incomplete Slurm job {job}")
        placement = [(int(line.split()[0]), line.split()[1])
                     for line in (job / "placement.txt").read_text().splitlines()]
        if len(placement) != nodes or any(count != 112 for count, _ in placement):
            raise ValueError(f"wrong MPI placement {job}")
        hashes = {Path(line.split(maxsplit=1)[1]).name: line.split()[0]
                  for line in (job / "input_binary_source.sha256").read_text().splitlines()}
        if hashes != EXPECTED:
            raise ValueError(f"wrong input/source/binary hashes {job}")
        for variant in VARIANTS:
            count = int(protocol.get(f"repeats_{variant}", protocol["repeats"]))
            for rep in range(count):
                rows.append(validate(job / f"{variant}_r{rep}", nodes,
                                     variant, rep, job.name.rsplit("_", 1)[-1]))

if not rows:
    raise SystemExit("No campaign data found")
fields = list(rows[0]) + [k for k in rows[-1] if k not in rows[0]]
with (OUT / f"wor223_weak_runs_{STEPS}step.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

counts = defaultdict(int)
for row in rows:
    if row["status"] == "valid":
        counts[f"{row['variant']}:{row['nodes']}"] += 1
print(json.dumps({"counts": dict(sorted(counts.items())),
                  "invalid": [x for x in rows if x["status"] != "valid"]}, indent=2))
