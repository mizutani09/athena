#!/usr/bin/env python3
"""Validate a fixed-solver matched MHD/FLD control (ideal or table overlay)."""
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
out = Path(sys.argv[2])
job_prefix = sys.argv[3] if len(sys.argv) > 3 else "matched_ideal"
expected_dt = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-4
output_stem = sys.argv[5] if len(sys.argv) > 5 else "table1_ideal"
out.mkdir(parents=True, exist_ok=True)
rows = []
for job in sorted(root.glob(f"{job_prefix}_[0-9]*")):
    if not job.is_dir():
        continue
    for ranks in (1, 8):
        for rep in range(3):
            for variant in ("mhd", "mhd_fld"):
                run = job / f"{variant}_p{ranks}_r{rep}"
                row = dict(job_id=job.name.rsplit("_", 1)[-1], ranks=ranks,
                           repeat=rep, variant=variant, status="invalid", reason="")
                try:
                    if not (run / "end.txt").exists():
                        raise ValueError("run incomplete")
                    log = (run / "stdout.log").read_text(errors="replace")
                    if "Terminating on cycle limit" not in log or "FATAL ERROR" in log:
                        raise ValueError("abnormal termination")
                    files = sorted(run.glob("performance_rank*.json"))
                    memfiles = sorted(run.glob("resources_rank*.txt"))
                    if len(files) != ranks or len(memfiles) != ranks:
                        raise ValueError("missing rank records")
                    maxwall = 0.0
                    sumwall = 0.0
                    sumimplicit = 0.0
                    maxnewton = 0
                    maxnl = 0.0
                    for f in files:
                        item = json.loads(f.read_text())
                        steps = item["steps"]
                        if len(steps) != 15 or [s["cycle"] for s in steps] != list(range(1, 16)):
                            raise ValueError("wrong window")
                        if any(not math.isclose(s["dt"], expected_dt, rel_tol=1e-12)
                               or s["global_cells"] != ranks*64**3 for s in steps):
                            raise ValueError("dt/cell mismatch")
                        if variant == "mhd_fld" and any(
                                s["newton_reason"] != "converged"
                                or max(s["newton_l2"], s["newton_max"]) > 1e-8
                                for s in steps):
                            raise ValueError("NR failure")
                        w = item["wall_seconds"]
                        if not math.isfinite(w) or w <= 0:
                            raise ValueError("invalid wall")
                        maxwall = max(maxwall, w)
                        sumwall += w
                        sumimplicit += item["seconds"]["fld_solve"]
                        maxnewton = max(maxnewton, sum(s["newton_iterations"] for s in steps))
                        maxnl = max(maxnl, *(max(s["newton_l2"], s["newton_max"])
                                              for s in steps))
                    rss = []
                    for f in memfiles:
                        m = re.search(r"maxrss_kb=(\d+)", f.read_text())
                        if not m:
                            raise ValueError("missing RSS")
                        rss.append(int(m.group(1))/1024)
                    lin = []
                    nr = []
                    pending = []
                    for line in log.splitlines():
                        if line.startswith("[LINEAR_FGMRES] "):
                            pending.append(line)
                        elif line.startswith("[NR] status="):
                            cycle = re.search(r"\bcycle=(\d+)", line)
                            if cycle and int(cycle.group(1)) >= 1:
                                nr.append(line)
                                lin.extend(pending)
                            pending.clear()
                    if variant == "mhd_fld":
                        if len(nr) != 15 or any("status=converged" not in line for line in nr):
                            raise ValueError("missing/nonconverged NR log")
                        residuals = [float(re.search(r"relative_residual=([^\s]+)", line).group(1))
                                     for line in lin]
                        targets = [float(re.search(r"target=([^\s]+)", line).group(1))
                                   for line in lin]
                        if not residuals or any(r > t for r, t in zip(residuals, targets)):
                            raise ValueError("linear true residual failure")
                        special_accepts = sum(any(
                            re.search(r"\b" + key + r"=1\b", line) for key in (
                                "precision_floor_accept", "inexact_accept",
                                "roundoff_accepted", "stagnation_stop", "breakdown"))
                            for line in lin)
                    else:
                        residuals = []
                        special_accepts = 0
                    row.update(status="valid", seconds_per_step=maxwall/15,
                               same_physical_time_wall_s=maxwall,
                               physical_time=15*expected_dt, mean_dt=expected_dt,
                               peak_rss_mib_rank=max(rss),
                               implicit_fraction_rank_mean=sumimplicit/sumwall,
                               newton_iterations=maxnewton,
                               max_nonlinear_residual=maxnl,
                               fgmres_iterations=sum(int(re.search(r"iterations=(\d+)", x).group(1))
                                                     for x in lin) if residuals else 0,
                               max_true_linear_residual=max(residuals) if residuals else 0,
                               backup_events=sum(log.count(tag) for tag in (
                                   "[NR_BACKWARD_RETRY]", "[NR_TANGENTIAL_FULL_RETRY]",
                                   "[NR_TANGENTIAL_DIRECTION_REJECTED]", "[NR_RELAXED]")),
                               linear_special_accepts=special_accepts)
                except Exception as exc:
                    row["reason"] = str(exc)
                rows.append(row)
fields = ("job_id", "ranks", "repeat", "variant", "status", "reason",
          "seconds_per_step", "same_physical_time_wall_s", "physical_time", "mean_dt",
          "peak_rss_mib_rank", "implicit_fraction_rank_mean", "newton_iterations",
          "fgmres_iterations", "max_true_linear_residual", "max_nonlinear_residual",
          "backup_events", "linear_special_accepts")
with (out / f"{output_stem}_runs.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore",
                       lineterminator="\n")
    w.writeheader(); w.writerows(rows)
summary = {}
for ranks in (1, 8):
    group = {v: [r for r in rows if r["ranks"] == ranks and r["variant"] == v
                 and r["status"] == "valid"] for v in ("mhd", "mhd_fld")}
    if not all(len(v) == 3 for v in group.values()):
        continue
    m = statistics.median(r["seconds_per_step"] for r in group["mhd"])
    f = statistics.median(r["seconds_per_step"] for r in group["mhd_fld"])
    summary[ranks] = dict(ranks=ranks, mhd_seconds_per_step=m,
                          mhd_fld_seconds_per_step=f, cost_ratio=f/m,
                          physical_time=15*expected_dt, mhd_wall_for_physical_time=15*m,
                          mhd_fld_wall_for_physical_time=15*f,
                          mhd_peak_rss_mib_rank=max(x["peak_rss_mib_rank"] for x in group["mhd"]),
                          mhd_fld_peak_rss_mib_rank=max(x["peak_rss_mib_rank"] for x in group["mhd_fld"]),
                          implicit_fraction_median=statistics.median(
                              x["implicit_fraction_rank_mean"] for x in group["mhd_fld"]),
                          paired_ratios=[group["mhd_fld"][i]["seconds_per_step"]/
                                         group["mhd"][i]["seconds_per_step"] for i in range(3)])
(out / f"{output_stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({"valid": sum(x["status"] == "valid" for x in rows),
                  "invalid": [x for x in rows if x["status"] != "valid"],
                  "summary": summary}, indent=2))
