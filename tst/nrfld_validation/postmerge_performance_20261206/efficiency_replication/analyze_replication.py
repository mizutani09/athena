#!/usr/bin/env python3
"""Validate extra FLD weak-scaling repeats and compare with Figure 11."""
import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
campaign = here.parent
root = Path(sys.argv[1])
out = here / "replication_summary.json"
reference = list(csv.DictReader((campaign / "analysis/figure11_runs.csv").open()))
expected_hashes = {
    "athinput.weak64": next(x["input_sha256"] for x in json.loads(
        (campaign / "run_manifest.json").read_text()) if x["kind"] == "weak"),
    "mhd_fld": (campaign / "build_configs/mhd_fld.sha256").read_text().split()[0],
    "src.sha256": (campaign / "src.sha256").read_bytes(),
}
expected_hashes["src.sha256"] = hashlib.sha256(expected_hashes["src.sha256"]).hexdigest()


def analyze(run, ranks):
    if not (run / "end.txt").exists():
        raise ValueError("incomplete run")
    log = (run / "stdout.log").read_text(errors="replace")
    if "Terminating on cycle limit" not in log or "FATAL ERROR" in log:
        raise ValueError("abnormal termination")
    if any(tag in log for tag in ("[NR_BACKWARD_RETRY]", "[NR_RELAXED]",
                                  "[NR_TANGENTIAL_FULL_RETRY]",
                                  "[NR_TANGENTIAL_DIRECTION_REJECTED]")):
        raise ValueError("backup mechanism invoked")
    files = sorted(run.glob("performance_rank*.json"))
    memfiles = sorted(run.glob("resources_rank*.txt"))
    if len(files) != ranks or len(memfiles) != ranks:
        raise ValueError("missing rank records")
    max_wall = 0.0
    peak_rss = 0
    for file in files:
        data = json.loads(file.read_text())
        steps = data["steps"]
        if len(steps) != 30 or [x["cycle"] for x in steps] != list(range(1, 31)):
            raise ValueError("wrong timing window")
        if any(not math.isclose(x["dt"], 1e-4, rel_tol=1e-12)
               or x["global_cells"] != ranks*64**3
               or x["newton_reason"] != "converged"
               or max(x["newton_l2"], x["newton_max"]) > 1e-8
               for x in steps):
            raise ValueError("physical/numerical mismatch")
        if not math.isfinite(data["wall_seconds"]) or data["wall_seconds"] <= 0:
            raise ValueError("invalid wall time")
        max_wall = max(max_wall, data["wall_seconds"])
    for file in memfiles:
        match = re.search(r"maxrss_kb=(\d+)", file.read_text())
        if not match:
            raise ValueError("missing RSS")
        peak_rss = max(peak_rss, int(match.group(1)))
    nr = []
    measured_linear = []
    pending = []
    for line in log.splitlines():
        if line.startswith("[LINEAR_FGMRES] "):
            pending.append(line)
        elif line.startswith("[NR] status="):
            cycle = re.search(r"\bcycle=(\d+)", line)
            if cycle and 1 <= int(cycle.group(1)) <= 30:
                nr.append(line)
                measured_linear.extend(pending)
            pending.clear()
    if len(nr) != 30 or any("status=converged" not in line for line in nr):
        raise ValueError("missing/nonconverged Newton record")
    if len(measured_linear) < 30:
        raise ValueError("missing FGMRES records")
    residuals = [float(re.search(r"relative_residual=([^\s]+)", x).group(1))
                 for x in measured_linear]
    targets = [float(re.search(r"target=([^\s]+)", x).group(1))
               for x in measured_linear]
    if any(not math.isfinite(r) or r > t for r, t in zip(residuals, targets)):
        raise ValueError("true linear residual failure")
    if any(re.search(r"\b(precision_floor_accept|inexact_accept|roundoff_accepted|"
                     r"stagnation_stop|breakdown)=1\b", x) for x in measured_linear):
        raise ValueError("special linear acceptance")
    return dict(seconds_per_step=max_wall/30,
                peak_rss_mib_rank=peak_rss/1024,
                newton_iterations=sum(int(re.search(r"\biterations=(\d+)", x).group(1))
                                      for x in nr),
                fgmres_iterations=sum(int(re.search(r"\biterations=(\d+)", x).group(1))
                                       for x in measured_linear),
                max_true_linear_residual=max(residuals))


rows = []
for nodes in (1, 20):
    jobs = sorted(root.glob(f"weak_n{nodes}_[0-9]*"))
    if len(jobs) != 1 or not (jobs[0] / "complete.txt").exists():
        raise SystemExit(f"expected one complete {nodes}-node replication job")
    job = jobs[0]
    hashes = {(Path(line.split(maxsplit=1)[1]).name): line.split()[0]
              for line in (job / "input_binary_source.sha256").read_text().splitlines()}
    if hashes != expected_hashes:
        raise ValueError(f"wrong input/binary/source hash in {job}")
    for rep in range(5):
        result = analyze(job / f"mhd_fld_r{rep}", 112*nodes)
        rows.append(dict(nodes=nodes, repeat=rep, job_id=job.name.rsplit("_", 1)[-1],
                         **result))

with (here / "replication_runs.csv").open("w", newline="") as file:
    fields = list(rows[0])
    writer = csv.DictWriter(file, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

groups = {}
for nodes in (1, 20):
    prior = [float(x["seconds_per_step"]) for x in reference
             if x["variant"] == "mhd_fld" and int(x["nodes"]) == nodes
             and x["status"] == "valid"]
    added = [x["seconds_per_step"] for x in rows if x["nodes"] == nodes]
    if len(prior) != 3 or len(added) != 5:
        raise ValueError("expected three original and five new windows")
    groups[nodes] = prior + added

rng = random.Random(20261206)
bootstrap = []
for _ in range(20000):
    one = statistics.median(rng.choices(groups[1], k=8))
    twenty = statistics.median(rng.choices(groups[20], k=8))
    bootstrap.append(one/twenty)
bootstrap.sort()
result = {
    "source_commit": "54494e9ee31c8abf87e2a7b9429748516383dd5d",
    "binary_sha256": expected_hashes["mhd_fld"],
    "original_repeats_per_scale": 3,
    "additional_repeats_per_scale": 5,
    "nodes": {str(n): {
        "seconds_per_step": groups[n],
        "median": statistics.median(groups[n]),
        "mean": statistics.mean(groups[n]),
        "range": [min(groups[n]), max(groups[n])]
    } for n in (1, 20)},
    "efficiency_ratio_of_medians": statistics.median(groups[1])/statistics.median(groups[20]),
    "efficiency_ratio_of_means": statistics.mean(groups[1])/statistics.mean(groups[20]),
    "observed_cross_range": [min(groups[1])/max(groups[20]),
                             max(groups[1])/min(groups[20])],
    "bootstrap_median_ratio_95pct_interval": [bootstrap[500], bootstrap[19499]],
    "bootstrap_note": "Descriptive resampling of eight windows per scale; node allocations are not randomized or paired."
}
out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
