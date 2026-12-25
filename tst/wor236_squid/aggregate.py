#!/usr/bin/env python3
"""Summarize WOR-236 runs from raw PBS logs and rank timers (stdlib only)."""
import argparse
import csv
import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path

ROOTS = ("pilots", "screens", "dt_screens", "dt_low", "dt_crossover", "newtoncap_screens", "main_abcg", "paired_rss")
PHASES = ("explicit_integrator", "fld_prepare", "fld_solve", "fld_sync", "fld_finish", "other", "output")
NUM = re.compile(r"([A-Za-z_][A-Za-z_0-9]*)=([^ ]+)")
NR_STATUS = re.compile(r"^\[NR\] status=(\S+)")
NR_CYCLE = re.compile(r"\bcycle=(\d+)")
NR_DT = re.compile(r"\bdt=([0-9.eE+-]+)")


def timestamp(value):
    # GNU date -Ins uses a comma for fractional seconds on SQUID.
    return datetime.fromisoformat(re.sub(r"\.(\d{6})\d+", r".\1", value.replace(",", ".")))


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def parse_solver(path):
    groups = []
    pending = []
    failures = []
    accepted_trials = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(("[LINEAR_FGMRES]", "[LINEAR_BICGSTAB]")):
            fields = dict(NUM.findall(line))
            pending.append(fields)
            if fields.get("failure", "none") != "none":
                failures.append(fields.get("failure"))
        elif line.startswith("[NR] "):
            status = NR_STATUS.search(line)
            if status:
                cycle = NR_CYCLE.search(line)
                dt = NR_DT.search(line)
                groups.append((int(cycle[1]) if cycle else -1,
                               status[1], float(dt[1]) if dt else float("nan"), pending))
                pending = []
        elif line.startswith("[NR_TRIAL] "):
            fields = dict(NUM.findall(line))
            if fields.get("accepted") == "1":
                accepted_trials.append(fields)
    timed = [sol for cyc, _, dt, sols in groups if cyc >= 1 and dt > 0 for sol in sols]
    timed_groups = [sols for cyc, _, dt, sols in groups if cyc >= 1 and dt > 0]
    first_physical = next((sols for cyc, _, dt, sols in groups if cyc == 0 and dt > 0), [])
    allsol = (timed + pending) if timed else [s for _, _, _, sols in groups for s in sols] + pending
    iters = [int(s["iterations"]) for s in timed if "iterations" in s]
    reductions = [int(s["reduction_calls"]) for s in timed if "reduction_calls" in s]
    preconditioner_calls = [int(s["preconditioner_calls"]) for s in timed if "preconditioner_calls" in s]
    true_resids = [float(s.get("true_relative_residual", s.get("relative_residual", "nan"))) for s in allsol]
    targets = [float(s["target"]) for s in allsol if "target" in s]
    return {
        "solver_calls_timed": len(timed), "iterations_timed_sum": sum(iters),
        "iterations_per_solve_timed": sum(iters) / len(iters) if iters else float("nan"),
        "reduction_calls_timed_sum": sum(reductions),
        "preconditioner_calls_timed_sum": sum(preconditioner_calls),
        "first_physical_step_linear_iterations": sum(int(s.get("iterations", 0)) for s in first_physical),
        "first_timed_step_linear_iterations": sum(int(s.get("iterations", 0)) for s in timed_groups[0]) if timed_groups else 0,
        "last_timed_step_linear_iterations": sum(int(s.get("iterations", 0)) for s in timed_groups[-1]) if timed_groups else 0,
        "true_linear_residual_max": max(true_resids, default=float("nan")),
        "linear_target": targets[0] if targets else float("nan"),
        "linear_target_met": int(bool(targets) and len(targets) == len(true_resids)
                                 and all(r <= t for r, t in zip(true_resids, targets))),
        "solver_failures": ";".join(failures),
        "last_solver_residual": true_resids[-1] if true_resids else float("nan"),
        "nr_last_status": groups[-1][1] if groups else "",
        "nr_statuses": ";".join(sorted({g[1] for g in groups})),
        "accepted_newton_trials": len(accepted_trials),
        "first_accepted_trial_l2": float(accepted_trials[0]["l2"]) if accepted_trials else float("nan"),
        "first_accepted_trial_max": float(accepted_trials[0]["max"]) if accepted_trials else float("nan"),
    }


def history(path):
    if not path.exists():
        return {}
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("#") and line.strip():
            try:
                rows.append([float(x) for x in line.split()])
            except ValueError:
                pass
    if len(rows) < 2:
        return {}
    a, b = rows[0], rows[-1]
    return {
        "final_physical_time": b[0],
        "mass_relative_change": (b[2] - a[2]) / a[2],
        "gas_plus_rad_energy_relative_change": ((b[9] + b[15]) - (a[9] + a[15])) / (a[9] + a[15]),
    }


def summarize(run):
    out = {"job_id": run.parent.name, "run": run.name, "family": run.parent.parent.name}
    out["source_commit"] = "54494e9ee31c8abf87e2a7b9429748516383dd5d"
    out["src_tree"] = "62db17d416cd7f2e733b134d95f939a7c33746cf"
    out["case"] = re.sub(r"^\d\d_", "", run.name)
    code = run / "exit_code.txt"
    out["exit_code"] = code.read_text().strip() if code.exists() else "pending"
    out["started_at"] = (run / "start.txt").read_text().strip() if (run / "start.txt").exists() else ""
    out["ended_at"] = (run / "end.txt").read_text().strip() if (run / "end.txt").exists() else ""
    if out["started_at"] and out["ended_at"]:
        out["elapsed_s"] = (timestamp(out["ended_at"]) - timestamp(out["started_at"])).total_seconds()
    hashes = run / "hashes.sha256"
    if hashes.exists():
        for line in hashes.read_text().splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                digest, name = parts
                if name.endswith((".input", "athinput.weak64")):
                    out["input_sha256"] = digest
                elif name.endswith(("/mhd_fld", "/mhd")):
                    out["binary_sha256"] = digest
    rss = []
    for path in run.glob("resources_*.txt"):
        match = re.search(r"maxrss_kb=(\d+)", path.read_text())
        if match:
            rss.append(int(match[1]))
    out["rss_rank_files"] = len(rss)
    if rss:
        out["max_rank_rss_kb"] = max(rss)
    nodefile = run.parent / "nodefile.txt"
    if nodefile.exists():
        nodes = sorted(set(nodefile.read_text().splitlines()))
        out["nodes"] = len(nodes)
        out["node_names"] = ";".join(nodes)
        out["allocated_slots"] = len(nodefile.read_text().splitlines())
        if "elapsed_s" in out:
            out["node_hours"] = out["elapsed_s"] * len(nodes) / 3600
    ranks = sorted(run.glob("performance_rank*.json"))
    out["rank_files"] = len(ranks)
    out["mpi_ranks"] = 1 if run.name.endswith("1r") else 64
    timers = []
    for p in ranks:
        try:
            timers.append(json.loads(p.read_text()))
        except (ValueError, OSError):
            pass
    rank0 = next((x for x in timers if x["rank"] == 0), None)
    if rank0 and rank0["steps"]:
        n = len(rank0["steps"])
        out.update({"timed_steps": n, "rank0_step_s": rank0["wall_seconds"] / n,
                    "maxrank_step_s": max(x["wall_seconds"] for x in timers) / n,
                    "newton_iterations_total": sum(x["newton_iterations"] for x in rank0["steps"]),
                    "newton_iterations_per_step": med([x["newton_iterations"] for x in rank0["steps"]]),
                    "newton_l2_max": max(x["newton_l2"] for x in rank0["steps"]),
                    "newton_maxnorm_max": max(x["newton_max"] for x in rank0["steps"]),
                    "newton_reasons": ";".join(sorted({x["newton_reason"] for x in rank0["steps"]})),
                    "dt": rank0["steps"][0]["dt"]})
        for phase in PHASES:
            out[phase + "_s_per_step"] = rank0["seconds"].get(phase, 0.0) / n
        out["compute_step_excluding_output_s"] = (rank0["wall_seconds"]
                                                  - rank0["seconds"].get("output", 0.0)) / n
        out["all_ranks_valid"] = int(len(timers) == (1 if run.name.endswith("1r") else 64))
    else:
        out["timed_steps"] = 0
    std = run / "stdout.log"
    if std.exists():
        out.update(parse_solver(std))
        out["cycle_limit_termination"] = int("Terminating on cycle limit" in std.read_text(errors="replace"))
    out.update(history(run / "final_weak64.hst"))
    expected = (90 if out["family"] in ("main_abcg", "paired_rss") else
                30 if out["family"] == "dt_crossover" else 3)
    out["expected_timed_steps"] = expected
    if out["exit_code"] == "0":
        if out.get("timed_steps", 0) != expected or out.get("cycle_limit_termination") != 1:
            out["status"] = out.get("nr_last_status") or "incomplete_or_missing_timer"
        elif out["case"] != "MHD" and (out.get("newton_reasons") != "converged"
                                              or out.get("linear_target_met") != 1):
            out["status"] = "completed_nonconverged"
        else:
            out["status"] = "completed"
    elif out["exit_code"] == "pending":
        out["status"] = "pending"
    else:
        if out.get("solver_failures"):
            out["status"] = out["solver_failures"]
        elif (float(out.get("last_solver_residual", "nan"))
              > float(out.get("linear_target", "nan"))):
            out["status"] = "linear_nonconverged"
        elif out["exit_code"] == "124":
            out["status"] = "timeout"
        else:
            out["status"] = out.get("nr_last_status") or "failed"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="remote WOR-236 results root")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs-output", type=Path)
    a = p.parse_args()
    rows = []
    jobs = []
    for family in ROOTS:
        for job in sorted((a.root / family).glob("*")):
            if job.is_dir():
                rows.extend(summarize(run) for run in sorted(job.iterdir()) if run.is_dir())
                meta = {"job_id": job.name, "family": family}
                for which in ("start", "end"):
                    path = job / (which + ".txt")
                    meta[which + "_at"] = path.read_text().strip() if path.exists() else ""
                nodefile = job / "nodefile.txt"
                if nodefile.exists():
                    meta["nodes"] = len(set(nodefile.read_text().splitlines()))
                    meta["node_names"] = ";".join(sorted(set(nodefile.read_text().splitlines())))
                if meta["start_at"] and meta["end_at"]:
                    meta["elapsed_s"] = (timestamp(meta["end_at"]) - timestamp(meta["start_at"])).total_seconds()
                    meta["node_hours"] = meta["elapsed_s"] * meta.get("nodes", 1) / 3600
                jobs.append(meta)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for row in rows for k in row})
    with a.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} runs to {a.output}")
    if a.jobs_output:
        a.jobs_output.parent.mkdir(parents=True, exist_ok=True)
        with a.jobs_output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sorted({k for row in jobs for k in row}))
            writer.writeheader()
            writer.writerows(jobs)
        print(f"wrote {len(jobs)} jobs to {a.jobs_output}")


if __name__ == "__main__":
    main()
