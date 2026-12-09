#!/usr/bin/env python3
"""Validate independent weak runs and bootstrap medians and efficiencies.

Usage: wor223_analyze_weak_extension.py EXTRACTED_REMOTE_ROOT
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
OUT = HERE / "wor223_weak_results"
OUT.mkdir(exist_ok=True)
STEPS = 90
NODES = (1, 50, 104)
VARIANTS = ("hd", "mhd", "mhd_fld")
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
        if not (job / "complete.txt").exists():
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
            for rep in range(int(protocol["repeats"])):
                rows.append(validate(job / f"{variant}_r{rep}", nodes,
                                     variant, rep, job.name.rsplit("_", 1)[-1]))

if not rows:
    raise SystemExit("No campaign data found")
fields = list(rows[0]) + [k for k in rows[-1] if k not in rows[0]]
with (OUT / f"wor223_weak_runs_{STEPS}step.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

groups = defaultdict(list)
for row in rows:
    if row["status"] == "valid":
        groups[row["variant"], row["nodes"]].append(row)


def percentile(sorted_values, p):
    i = p * (len(sorted_values)-1)
    lo = int(i)
    return sorted_values[lo] * (1-(i-lo)) + sorted_values[min(lo+1, len(sorted_values)-1)] * (i-lo)


rng = random.Random(20261207 + STEPS)
draws = 50000
boot = {}
for variant in VARIANTS:
    for nodes in NODES:
        times = [x["seconds_per_step"] for x in groups[variant, nodes]]
        if times:
            boot[variant, nodes] = [statistics.median(rng.choices(times, k=len(times)))
                                    for _ in range(draws)]

summary = {}
for variant in VARIANTS:
    for nodes in NODES:
        group = groups[variant, nodes]
        if not group:
            continue
        times = [x["seconds_per_step"] for x in group]
        median = statistics.median(times)
        meddraws = boot[variant, nodes]
        ci = [percentile(sorted(meddraws), p) for p in (.025, .975)]
        rates = sorted(64**3/t for t in meddraws)
        base = groups[variant, 1]
        if base and nodes != 1:
            base_med = statistics.median(x["seconds_per_step"] for x in base)
            efficiency = base_med/median
            efficiencies = sorted(b/t for b, t in zip(boot[variant, 1], meddraws))
            efficiency_ci = [percentile(efficiencies, p) for p in (.025, .975)]
            base_times = [x["seconds_per_step"] for x in base]
            efficiency_observed_cross_range = [min(base_times)/max(times),
                                               max(base_times)/min(times)]
        else:
            efficiency, efficiency_ci = 1., [1., 1.]
            efficiency_observed_cross_range = [1., 1.]
        summary[f"{variant}:{nodes}"] = dict(
            variant=variant, active_nodes=nodes, mpi_ranks=112*nodes,
            valid_repeats=len(group), timed_steps=STEPS,
            seconds_per_step_median=median,
            seconds_per_step_observed_range=[min(times), max(times)],
            seconds_per_step_median_bootstrap95=ci,
            zone_updates_s_rank=64**3/median,
            zone_updates_s_rank_observed_range=[64**3/max(times), 64**3/min(times)],
            zone_updates_s_rank_median_bootstrap95=[percentile(rates, p) for p in (.025, .975)],
            weak_scaling_efficiency=efficiency,
            weak_scaling_efficiency_bootstrap95=efficiency_ci,
            weak_scaling_efficiency_observed_cross_range=efficiency_observed_cross_range,
            peak_rss_mib_rank_max=max(x["peak_rss_mib_rank"] for x in group),
            newton_iterations_per_step_range=[min(x["newton_iterations"]/STEPS for x in group),
                                               max(x["newton_iterations"]/STEPS for x in group)],
            fgmres_iterations_per_step_range=[min(x["fgmres_iterations"]/STEPS for x in group),
                                                max(x["fgmres_iterations"]/STEPS for x in group)],
            mg_vcycles_per_step_range=[min(x["mg_vcycles"]/STEPS for x in group),
                                        max(x["mg_vcycles"]/STEPS for x in group)],
            max_true_linear_residual=max(x["max_true_linear_residual"] for x in group),
            max_nonlinear_l2=max(x["max_nonlinear_l2"] for x in group),
            max_nonlinear_max=max(x["max_nonlinear_max"] for x in group),
            backup_events=sum(x["backup_events"] for x in group),
            special_linear_accepts=sum(x["special_linear_accepts"] for x in group),
            implicit_fraction_rank_mean_median=statistics.median(
                x["implicit_fraction_rank_mean"] for x in group),
            job_ids=sorted(set(x["job_id"] for x in group)))

(OUT / f"wor223_weak_summary_{STEPS}step.json").write_text(json.dumps(dict(
    source_commit=SOURCE_COMMIT, src_tree=SOURCE_TREE,
    protocol=f"one warmup plus {STEPS} timed steps; no output during window",
    bootstrap_draws=draws, bootstrap_seed=20261207+STEPS,
    bootstrap_note="Percentile bootstrap resamples runs independently at each node count; the 1-node denominator is resampled for all nonbaseline efficiencies. Runs in one Slurm allocation may have shared node effects.",
    conditions=summary, invalid_runs=[x for x in rows if x["status"] != "valid"]), indent=2)+"\n")
with (OUT / f"wor223_weak_figure_data_{STEPS}step.csv").open("w", newline="") as f:
    fields = ("variant", "active_nodes", "mpi_ranks", "valid_repeats", "timed_steps",
              "seconds_per_step_median", "seconds_per_step_range_min",
              "seconds_per_step_range_max", "seconds_per_step_median_ci95_low",
              "seconds_per_step_median_ci95_high", "zone_updates_s_rank",
              "zone_updates_s_rank_range_min", "zone_updates_s_rank_range_max",
              "zone_updates_s_rank_median_ci95_low", "zone_updates_s_rank_median_ci95_high",
              "weak_scaling_efficiency", "weak_scaling_efficiency_ci95_low",
              "weak_scaling_efficiency_ci95_high")
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for variant in VARIANTS:
        for nodes in NODES:
            key = f"{variant}:{nodes}"
            if key not in summary:
                continue
            s = summary[key]
            writer.writerow(dict(variant=variant, active_nodes=nodes,
                mpi_ranks=s["mpi_ranks"], valid_repeats=s["valid_repeats"], timed_steps=STEPS,
                seconds_per_step_median=s["seconds_per_step_median"],
                seconds_per_step_range_min=s["seconds_per_step_observed_range"][0],
                seconds_per_step_range_max=s["seconds_per_step_observed_range"][1],
                seconds_per_step_median_ci95_low=s["seconds_per_step_median_bootstrap95"][0],
                seconds_per_step_median_ci95_high=s["seconds_per_step_median_bootstrap95"][1],
                zone_updates_s_rank=s["zone_updates_s_rank"],
                zone_updates_s_rank_range_min=s["zone_updates_s_rank_observed_range"][0],
                zone_updates_s_rank_range_max=s["zone_updates_s_rank_observed_range"][1],
                zone_updates_s_rank_median_ci95_low=s["zone_updates_s_rank_median_bootstrap95"][0],
                zone_updates_s_rank_median_ci95_high=s["zone_updates_s_rank_median_bootstrap95"][1],
                weak_scaling_efficiency=s["weak_scaling_efficiency"],
                weak_scaling_efficiency_ci95_low=s["weak_scaling_efficiency_bootstrap95"][0],
                weak_scaling_efficiency_ci95_high=s["weak_scaling_efficiency_bootstrap95"][1]))
print(json.dumps({"counts": {f"{v}:{n}": len(groups[v, n]) for v in VARIANTS for n in NODES},
                  "invalid": [x for x in rows if x["status"] != "valid"]}, indent=2))
