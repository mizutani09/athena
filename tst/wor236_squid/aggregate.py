#!/usr/bin/env python3
"""Summarize WOR-236 runs from raw PBS logs and rank timers (stdlib only)."""
import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

ROOTS = ("pilots", "screens", "dt_screens", "dt_low", "main_abcg")
PHASES = ("explicit_integrator", "fld_prepare", "fld_solve", "fld_sync", "fld_finish", "other", "output")
NUM = re.compile(r"([A-Za-z_]+)=([^ ]+)")
NR = re.compile(r"^\[NR\] status=(\S+).*?cycle=(\d+).*? dt=([0-9.eE+-]+)")


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def parse_solver(path):
    groups = []
    pending = []
    failures = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(("[LINEAR_FGMRES]", "[LINEAR_BICGSTAB]")):
            fields = dict(NUM.findall(line))
            pending.append(fields)
            if fields.get("failure", "none") != "none":
                failures.append(fields.get("failure"))
        elif line.startswith("[NR] "):
            m = NR.search(line)
            if m:
                groups.append((int(m[2]), m[1], float(m[3]), pending))
                pending = []
    timed = [sol for cyc, _, dt, sols in groups if cyc >= 1 and dt > 0 for sol in sols]
    allsol = timed or [s for _, _, _, sols in groups for s in sols] + pending
    iters = [int(s["iterations"]) for s in timed if "iterations" in s]
    true_resids = [float(s.get("true_relative_residual", s.get("relative_residual", "nan"))) for s in allsol]
    return {
        "solver_calls_timed": len(timed), "iterations_timed_sum": sum(iters),
        "iterations_per_solve_timed": sum(iters) / len(iters) if iters else float("nan"),
        "true_linear_residual_max": max(true_resids, default=float("nan")),
        "solver_failures": ";".join(failures),
        "last_solver_residual": true_resids[-1] if true_resids else float("nan"),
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
    out["case"] = re.sub(r"^\d\d_", "", run.name)
    code = run / "exit_code.txt"
    out["exit_code"] = code.read_text().strip() if code.exists() else "pending"
    out["started_at"] = (run / "start.txt").read_text().strip() if (run / "start.txt").exists() else ""
    out["ended_at"] = (run / "end.txt").read_text().strip() if (run / "end.txt").exists() else ""
    ranks = sorted(run.glob("performance_rank*.json"))
    out["rank_files"] = len(ranks)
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
        out["all_ranks_valid"] = int(len(timers) == (1 if run.name.endswith("1r") else 64))
    else:
        out["timed_steps"] = 0
    std = run / "stdout.log"
    if std.exists():
        out.update(parse_solver(std))
    out.update(history(run / "final_weak64.hst"))
    if out["exit_code"] == "0":
        out["status"] = "completed" if out.get("timed_steps", 0) else "missing_timer"
    elif out["exit_code"] == "pending":
        out["status"] = "pending"
    else:
        out["status"] = out.get("solver_failures") or ("timeout" if out["exit_code"] == "124" else "failed")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="remote WOR-236 results root")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = []
    for family in ROOTS:
        for job in sorted((a.root / family).glob("*")):
            if job.is_dir():
                rows.extend(summarize(run) for run in sorted(job.iterdir()) if run.is_dir())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for row in rows for k in row})
    with a.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} runs to {a.output}")


if __name__ == "__main__":
    main()
