#!/usr/bin/env python3
"""Validate final-source HD+FLD strict weak-scaling runs."""
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
NODES = (1, 5, 10, 20)
VARIANTS = ("hd_fld",)
EXPECTED_HASHES = {
    "athinput.weak64": "36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012",
    "hd_fld": "413771165508436676e9247e115426de45ed918ed22e3f85443a78a90ca04a5c",
    "src.sha256": "f03df40db657fed5c1c31576dff7ca8cd599b38a562a1dce712726d62ac50424",
}
FIELDS = ("nodes", "ranks", "variant", "repeat", "job_id", "status", "reason",
          "seconds_per_step", "zone_updates_s_rank", "window_wall_s",
          "physical_time", "mean_dt", "peak_rss_mib_rank", "newton_iterations",
          "fgmres_iterations", "mg_vcycles_inferred", "max_true_linear_residual",
          "max_nonlinear_l2", "max_nonlinear_max", "backup_events",
          "linear_special_accepts",
          "implicit_fraction_rank_mean")


def tags(line):
    return dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", line))


def solver_log(path, measured):
    pending = []
    result = {"newton_iterations": 0, "fgmres_iterations": 0,
              "mg_vcycles_inferred": 0, "max_true_linear_residual": 0.0,
              "max_nonlinear_l2": 0.0, "max_nonlinear_max": 0.0,
              "backup_events": 0, "linear_special_accepts": 0,
              "nr_calls": 0, "linear_calls": 0}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("[LINEAR_FGMRES] "):
            pending.append(tags(line))
        elif line.startswith("[NR] status="):
            t = tags(line)
            if "cycle" not in t:
                pending.clear()
                continue
            cycle = int(t["cycle"])
            if cycle in measured:
                if t["status"] != "converged":
                    raise ValueError("NR status=" + t["status"])
                result["nr_calls"] += 1
                result["newton_iterations"] += int(t["iterations"])
                result["max_nonlinear_l2"] = max(result["max_nonlinear_l2"],
                                                   float(t["final_l2"]))
                result["max_nonlinear_max"] = max(result["max_nonlinear_max"],
                                                    float(t["final_max"]))
                for p in pending:
                    result["linear_calls"] += 1
                    it = int(p["iterations"])
                    residual = float(p["relative_residual"])
                    target = float(p["target"])
                    if not math.isfinite(residual) or residual > target:
                        raise ValueError(f"true linear residual {residual} > {target}")
                    if p.get("preconditioner") not in ("mg", "mg_vcycle"):
                        raise ValueError("unexpected preconditioner")
                    result["fgmres_iterations"] += it
                    result["mg_vcycles_inferred"] += it * int(p["mg_vcycles"])
                    result["max_true_linear_residual"] = max(
                        result["max_true_linear_residual"], residual)
                    result["linear_special_accepts"] += int(any(
                        p.get(key) == "1" for key in (
                            "precision_floor_accept", "inexact_accept",
                            "roundoff_accepted", "stagnation_stop", "breakdown")))
            pending.clear()
        elif any(x in line for x in ("[NR_BACKWARD_RETRY]", "[NR_TANGENTIAL_FULL_RETRY]",
                                       "[NR_TANGENTIAL_DIRECTION_REJECTED]",
                                       "[NR_RELAXED]")):
            result["backup_events"] += 1
    return result


def analyze_run(run, nodes, variant, repeat, job_id):
    ranks = nodes * 112
    base = dict(nodes=nodes, ranks=ranks, variant=variant, repeat=repeat,
                job_id=job_id, status="invalid", reason="")
    try:
        job = run.parent
        if not (job / "complete.txt").exists():
            raise ValueError("job incomplete")
        actual_hashes = {}
        for line in (job / "input_binary_source.sha256").read_text().splitlines():
            parts = line.split()
            if len(parts) != 2:
                raise ValueError("malformed SHA-256 record")
            actual_hashes[Path(parts[1]).name] = parts[0]
        if actual_hashes != EXPECTED_HASHES:
            raise ValueError("input/binary/source SHA-256 mismatch")
        placement = [line.split() for line in (job / "placement.txt").read_text().splitlines()]
        if len(placement) != nodes or any(len(line) != 2 or int(line[0]) != 112
                                          for line in placement):
            raise ValueError("unexpected MPI placement")
        if not (run / "end.txt").exists():
            raise ValueError("run incomplete")
        stdout = (run / "stdout.log").read_text(errors="replace")
        if "Terminating on cycle limit" not in stdout or "FATAL ERROR" in stdout:
            raise ValueError("abnormal termination")
        files = sorted(run.glob("performance_rank*.json"))
        resources = sorted(run.glob("resources_rank*.txt"))
        if len(files) != ranks or len(resources) != ranks:
            raise ValueError(f"rank records {len(files)}/{len(resources)} vs {ranks}")
        wall = 0.0
        maxrss = 0
        mean_wall = 0.0
        mean_implicit = 0.0
        rank0 = None
        for f in files:
            item = json.loads(f.read_text())
            if item["rank"] == 0:
                rank0 = item
            steps = item["steps"]
            if len(steps) != 30 or [s["cycle"] for s in steps] != list(range(1, 31)):
                raise ValueError(f"wrong window in {f.name}")
            if any(not math.isclose(s["dt"], 1e-4, rel_tol=1e-12)
                   or s["global_cells"] != ranks * 64**3 for s in steps):
                raise ValueError(f"dt/cell mismatch in {f.name}")
            if variant == "hd_fld" and any(
                    s["newton_reason"] != "converged"
                    or max(s["newton_l2"], s["newton_max"]) > 1e-8
                    for s in steps):
                raise ValueError(f"nonlinear failure in {f.name}")
            w = item["wall_seconds"]
            if not math.isfinite(w) or w <= 0:
                raise ValueError(f"invalid wall time in {f.name}")
            wall = max(wall, w)
            mean_wall += w / ranks
            mean_implicit += item["seconds"]["fld_solve"] / ranks
        for f in resources:
            m = re.search(r"maxrss_kb=(\d+)", f.read_text())
            if not m:
                raise ValueError(f"missing RSS in {f.name}")
            maxrss = max(maxrss, int(m.group(1)))
        if rank0 is None:
            raise ValueError("missing rank 0")
        solver = solver_log(run / "stdout.log", set(range(1, 31))) if variant == "hd_fld" else {}
        if variant == "hd_fld" and (solver["nr_calls"] != 30
                                     or solver["linear_calls"] == 0):
            raise ValueError("incomplete NR/linear log")
        base.update(status="valid", reason="", seconds_per_step=wall / 30,
                    zone_updates_s_rank=64**3 * 30 / wall,
                    window_wall_s=wall, physical_time=30e-4,
                    mean_dt=1e-4, peak_rss_mib_rank=maxrss / 1024,
                    implicit_fraction_rank_mean=mean_implicit / mean_wall,
                    **{k: solver.get(k, 0) for k in (
                        "newton_iterations", "fgmres_iterations", "mg_vcycles_inferred",
                        "max_true_linear_residual", "max_nonlinear_l2",
                        "max_nonlinear_max", "backup_events",
                        "linear_special_accepts")})
    except Exception as exc:
        base["reason"] = str(exc)
    return base


rows = []
for nodes in NODES:
    jobs = sorted(ROOT.glob(f"weak_n{nodes}_*"))
    jobs = [p for p in jobs if p.is_dir()]
    for job in jobs:
        job_id = job.name.rsplit("_", 1)[-1]
        for variant in VARIANTS:
            for rep in range(3):
                rows.append(analyze_run(job / f"{variant}_r{rep}", nodes,
                                        variant, rep, job_id))
with (OUT / "hd_fld_runs.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore",
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

groups = defaultdict(list)
for row in rows:
    if row["status"] == "valid":
        groups[row["variant"], row["nodes"]].append(row)
summary = {}
for variant in VARIANTS:
    base = groups.get((variant, 1), [])
    base_time = statistics.median(x["seconds_per_step"] for x in base) if len(base) == 3 else None
    for nodes in NODES:
        group = groups.get((variant, nodes), [])
        if len(group) != 3:
            continue
        times = [x["seconds_per_step"] for x in group]
        median = statistics.median(times)
        summary[f"{variant}:{nodes}"] = dict(
            nodes=nodes, variant=variant, n=3, seconds_per_step_median=median,
            seconds_per_step_range=[min(times), max(times)],
            zone_updates_s_rank_median=64**3 / median,
            weak_efficiency=base_time / median if base_time else None,
            peak_rss_mib_rank_max=max(x["peak_rss_mib_rank"] for x in group),
            newton_iterations=[x["newton_iterations"] for x in group],
            fgmres_iterations=[x["fgmres_iterations"] for x in group],
            mg_vcycles_inferred=[x["mg_vcycles_inferred"] for x in group],
            max_true_linear_residual=max(x["max_true_linear_residual"] for x in group),
            max_nonlinear_l2=max(x["max_nonlinear_l2"] for x in group),
            max_nonlinear_max=max(x["max_nonlinear_max"] for x in group),
            backup_events=[x["backup_events"] for x in group],
            linear_special_accepts=[x["linear_special_accepts"] for x in group],
            implicit_fraction_median=statistics.median(
                x["implicit_fraction_rank_mean"] for x in group),
            job_ids=sorted(set(x["job_id"] for x in group)))
(OUT / "hd_fld_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({"valid": sum(x["status"] == "valid" for x in rows),
                  "invalid": [x for x in rows if x["status"] != "valid"],
                  "groups": len(summary)}, indent=2))
