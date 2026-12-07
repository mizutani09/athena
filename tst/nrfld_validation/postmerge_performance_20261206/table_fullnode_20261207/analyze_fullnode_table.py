#!/usr/bin/env python3
"""Validate full-node material-EoS matched runs and prepare paper Table 1."""
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
IDEAL = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
FIELDS = ("eos", "nodes", "ranks", "variant", "repeat", "job_id", "status",
          "reason", "seconds_per_step", "window_wall_s", "physical_time",
          "peak_rss_mib_rank", "implicit_fraction_rank_mean", "newton_iterations",
          "fgmres_iterations", "mg_vcycles_inferred", "max_true_linear_residual",
          "max_nonlinear_l2", "max_nonlinear_max", "backup_events",
          "linear_special_accepts")


def tags(line):
    return dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", line))


def solver_log(path):
    pending = []
    result = dict(newton_iterations=0, fgmres_iterations=0,
                  mg_vcycles_inferred=0, max_true_linear_residual=0.0,
                  max_nonlinear_l2=0.0, max_nonlinear_max=0.0,
                  backup_events=0, linear_special_accepts=0, nr_calls=0,
                  linear_calls=0)
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("[LINEAR_FGMRES] "):
            pending.append(tags(line))
        elif line.startswith("[NR] status="):
            t = tags(line)
            if "cycle" in t and int(t["cycle"]) in range(1, 16):
                if t["status"] != "converged":
                    raise ValueError("NR status=" + t["status"])
                result["nr_calls"] += 1
                result["newton_iterations"] += int(t["iterations"])
                result["max_nonlinear_l2"] = max(result["max_nonlinear_l2"],
                                                   float(t["final_l2"]))
                result["max_nonlinear_max"] = max(result["max_nonlinear_max"],
                                                    float(t["final_max"]))
                for p in pending:
                    residual = float(p["relative_residual"])
                    target = float(p["target"])
                    if not math.isfinite(residual) or residual > target:
                        raise ValueError("true linear residual exceeds target")
                    if p.get("preconditioner") not in ("mg", "mg_vcycle"):
                        raise ValueError("unexpected preconditioner")
                    it = int(p["iterations"])
                    result["linear_calls"] += 1
                    result["fgmres_iterations"] += it
                    result["mg_vcycles_inferred"] += it * int(p["mg_vcycles"])
                    result["max_true_linear_residual"] = max(
                        result["max_true_linear_residual"], residual)
                    result["linear_special_accepts"] += int(any(
                        p.get(k) == "1" for k in ("precision_floor_accept",
                                               "inexact_accept", "roundoff_accepted",
                                               "stagnation_stop", "breakdown")))
            pending.clear()
        elif any(k in line for k in ("[NR_BACKWARD_RETRY]",
                                      "[NR_TANGENTIAL_FULL_RETRY]",
                                      "[NR_TANGENTIAL_DIRECTION_REJECTED]",
                                      "[NR_RELAXED]")):
            result["backup_events"] += 1
    if result["nr_calls"] != 15 or result["linear_calls"] == 0:
        raise ValueError("incomplete NR/linear solver log")
    return result


def analyze(run, nodes, variant, rep, job_id):
    ranks = 112 * nodes
    row = dict(eos="table", nodes=nodes, ranks=ranks, variant=variant,
               repeat=rep, job_id=job_id, status="invalid", reason="")
    try:
        if not (run / "end.txt").exists():
            raise ValueError("incomplete run")
        stdout = (run / "stdout.log").read_text(errors="replace")
        if "Terminating on cycle limit" not in stdout or "FATAL ERROR" in stdout:
            raise ValueError("abnormal termination")
        files = list(run.glob("performance_rank*.json"))
        resources = list(run.glob("resources_rank*.txt"))
        if len(files) != ranks or len(resources) != ranks:
            raise ValueError("missing rank records")
        max_wall = 0.0
        mean_wall = 0.0
        mean_implicit = 0.0
        for f in files:
            p = json.loads(f.read_text())
            steps = p["steps"]
            if len(steps) != 15 or [s["cycle"] for s in steps] != list(range(1, 16)):
                raise ValueError("wrong measured window")
            if any(not math.isclose(s["dt"], 1e-5, rel_tol=1e-12)
                   or s["global_cells"] != ranks * 64**3 for s in steps):
                raise ValueError("dt/cell mismatch")
            if variant == "mhd_fld" and any(
                    s["newton_reason"] != "converged"
                    or max(s["newton_l2"], s["newton_max"]) > 1e-8
                    for s in steps):
                raise ValueError("nonlinear failure")
            w = p["wall_seconds"]
            if not math.isfinite(w) or w <= 0:
                raise ValueError("invalid wall time")
            max_wall = max(max_wall, w)
            mean_wall += w / ranks
            mean_implicit += p["seconds"]["fld_solve"] / ranks
        peak_rss = 0
        for f in resources:
            m = re.search(r"maxrss_kb=(\d+)", f.read_text())
            if not m:
                raise ValueError("missing RSS")
            peak_rss = max(peak_rss, int(m.group(1)))
        solver = solver_log(run / "stdout.log") if variant == "mhd_fld" else {}
        row.update(status="valid", seconds_per_step=max_wall / 15,
                   window_wall_s=max_wall, physical_time=15e-5,
                   peak_rss_mib_rank=peak_rss / 1024,
                   implicit_fraction_rank_mean=mean_implicit / mean_wall,
                   **{k: solver.get(k, 0) for k in (
                       "newton_iterations", "fgmres_iterations",
                       "mg_vcycles_inferred", "max_true_linear_residual",
                       "max_nonlinear_l2", "max_nonlinear_max",
                       "backup_events", "linear_special_accepts")})
    except Exception as exc:
        row["reason"] = str(exc)
    return row


rows = []
for job in sorted(ROOT.glob("table_n*_*")):
    if not job.is_dir():
        continue
    m = re.fullmatch(r"table_n(\d+)_(\d+)", job.name)
    if not m:
        continue
    nodes, job_id = int(m.group(1)), m.group(2)
    for rep in range(3):
        for variant in ("mhd", "mhd_fld"):
            rows.append(analyze(job / f"{variant}_r{rep}", nodes, variant,
                                rep, job_id))
with (OUT / "table_fullnode_runs.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore",
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

with IDEAL.open(newline="") as f:
    ideal_rows = [r for r in csv.DictReader(f)
                  if r["status"] == "valid" and r["variant"] in ("mhd", "mhd_fld")
                  and int(r["nodes"]) in (1, 20)]
summary = []
for eos, all_rows in (("ideal", ideal_rows), ("table", rows)):
    for nodes in (1, 20, 5):
        selected = [r for r in all_rows if int(r["nodes"]) == nodes
                    and r["status"] == "valid"]
        group = {v: sorted((r for r in selected if r["variant"] == v),
                           key=lambda r: int(r["repeat"]))
                 for v in ("mhd", "mhd_fld")}
        if any(len(group[v]) != 3 for v in group):
            continue
        a = [float(r["seconds_per_step"]) for r in group["mhd"]]
        b = [float(r["seconds_per_step"]) for r in group["mhd_fld"]]
        paired = [bb / aa for aa, bb in zip(a, b)]
        summary.append(dict(eos=eos, nodes=nodes, ranks=nodes * 112,
                            repeats=3,
                            mhd_seconds_per_step_median=statistics.median(a),
                            mhd_seconds_per_step_range=[min(a), max(a)],
                            mhd_fld_seconds_per_step_median=statistics.median(b),
                            mhd_fld_seconds_per_step_range=[min(b), max(b)],
                            cost_ratio_of_medians=statistics.median(b) / statistics.median(a),
                            paired_cost_ratio_median=statistics.median(paired),
                            paired_cost_ratio_range=[min(paired), max(paired)],
                            mhd_peak_rss_mib_rank_max=max(float(r["peak_rss_mib_rank"])
                                                       for r in group["mhd"]),
                            mhd_fld_peak_rss_mib_rank_max=max(float(r["peak_rss_mib_rank"])
                                                           for r in group["mhd_fld"]),
                            implicit_fraction_median=statistics.median(
                                float(r["implicit_fraction_rank_mean"])
                                for r in group["mhd_fld"])))
(OUT / "table1_fullnode.json").write_text(json.dumps(summary, indent=2) + "\n")
with (OUT / "table1_fullnode.csv").open("w", newline="") as f:
    if summary:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
print(json.dumps(dict(valid=sum(r["status"] == "valid" for r in rows),
                      invalid=[r for r in rows if r["status"] != "valid"],
                      summary=summary), indent=2))
