#!/usr/bin/env python3
"""Check every completed WOR-211 restart segment and preserve solver counts."""
import argparse
import json
import math
import re
from pathlib import Path


def tags(line):
    return dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", line))


def audit(case_dir, expected_tlim):
    if not (case_dir / "complete.txt").exists():
        raise ValueError("case has not reached physical end time")
    stages = sorted(case_dir.glob("stage_*"), key=lambda p: int(p.name.split("_")[-1]))
    if [int(p.name.split("_")[-1]) for p in stages] != list(range(len(stages))):
        raise ValueError("missing stage")
    cycles = set()
    summary = dict(stages=[], newton_calls=0, newton_iterations=0,
                   fgmres_calls=0, fgmres_iterations=0, mg_vcycles_inferred=0,
                   max_true_linear_residual=0.0, max_final_nonlinear_l2=0.0,
                   max_final_nonlinear_max=0.0, backup_events=0,
                   relaxed_accepts=0, peak_rank_rss_mib=0.0)
    for n, stage in enumerate(stages):
        log = stage / "stdout.log"
        if not (stage / "end.txt").exists() or not log.exists():
            raise ValueError("incomplete stage " + stage.name)
        stage_info = dict(stage=n, job_id=None, nr_calls=0, fgmres_calls=0,
                          fgmres_iterations=0, max_true_linear_residual=0.0,
                          backup_events=0)
        job = (stage / "slurm_job.txt").read_text(errors="replace")
        match = re.search(r"JobId=(\d+)", job)
        if match:
            stage_info["job_id"] = match.group(1)
        last_line = None
        with log.open(errors="replace") as stream:
            for line in stream:
                if "FATAL ERROR" in line or "Segmentation fault" in line:
                    raise ValueError("fatal solver log in " + stage.name)
                if line.startswith("[NR] status="):
                    t = tags(line)
                    # Restart can log a zero-dt initialization as
                    # status=converged at the first cycle of the new stage.
                    # It is not a physical timestep and is followed by the
                    # actual NR solve with the same cycle number.
                    if t["status"] == "dt_zero_initialization" or float(t.get("dt", "nan")) == 0.0:
                        continue
                    if t["status"] not in ("converged", "accepted_backward_retry"):
                        raise ValueError("nonconverged Newton in " + stage.name)
                    cycle = int(t["cycle"])
                    if cycle in cycles:
                        raise ValueError("duplicate physical cycle " + str(cycle))
                    cycles.add(cycle)
                    summary["newton_calls"] += 1
                    summary["newton_iterations"] += int(t["iterations"])
                    summary["max_final_nonlinear_l2"] = max(
                        summary["max_final_nonlinear_l2"], float(t["final_l2"]))
                    summary["max_final_nonlinear_max"] = max(
                        summary["max_final_nonlinear_max"], float(t["final_max"]))
                    stage_info["nr_calls"] += 1
                    if t["status"] != "converged":
                        summary["backup_events"] += 1
                        stage_info["backup_events"] += 1
                elif line.startswith("[LINEAR_FGMRES] "):
                    t = tags(line)
                    actual, target = float(t["relative_residual"]), float(t["target"])
                    if not math.isfinite(actual) or actual > target:
                        raise ValueError("FGMRES true residual above target")
                    if any(t.get(k) == "1" for k in
                           ("precision_floor_accept", "inexact_accept",
                            "roundoff_accepted", "stagnation_stop", "breakdown")):
                        summary["relaxed_accepts"] += 1
                    it = int(t["iterations"])
                    summary["fgmres_calls"] += 1
                    summary["fgmres_iterations"] += it
                    summary["mg_vcycles_inferred"] += it * int(t["mg_vcycles"])
                    summary["max_true_linear_residual"] = max(
                        summary["max_true_linear_residual"], actual)
                    stage_info["fgmres_calls"] += 1
                    stage_info["fgmres_iterations"] += it
                    stage_info["max_true_linear_residual"] = max(
                        stage_info["max_true_linear_residual"], actual)
                elif line.startswith(("[NR_BACKWARD_RETRY]", "[NR_TANGENTIAL_",
                                      "[NR_RELAXED]")):
                    summary["backup_events"] += 1
                    stage_info["backup_events"] += 1
                elif line.startswith("Terminating on "):
                    last_line = line.strip()
                elif line.startswith("time=") and "cycle=" in line:
                    t = tags(line)
                    stage_info["end_time_code"] = float(t["time"])
                    stage_info["end_cycle"] = int(t["cycle"])
        stage_info["termination"] = last_line
        expected = "Terminating on time limit" if n == len(stages) - 1 \
                   else "Terminating on wall-time limit"
        if last_line != expected:
            raise ValueError("unexpected stage termination " + str(last_line))
        if n == len(stages) - 1 and not math.isclose(
                stage_info["end_time_code"], expected_tlim, rel_tol=1e-9):
            raise ValueError("wrong final physical time")
        files = list(stage.glob("resources_rank*.txt"))
        if len(files) != 2048:
            raise ValueError("missing rank memory records in " + stage.name)
        rss = []
        for path in files:
            m = re.search(r"maxrss_kb=(\d+)", path.read_text())
            if not m:
                raise ValueError("missing peak RSS in " + path.name)
            rss.append(int(m.group(1)) / 1024)
        stage_info["peak_rank_rss_mib"] = max(rss)
        summary["peak_rank_rss_mib"] = max(summary["peak_rank_rss_mib"], max(rss))
        summary["stages"].append(stage_info)
    end_cycle = summary["stages"][-1]["end_cycle"]
    if len(cycles) != end_cycle or cycles != set(range(end_cycle)):
        raise ValueError("incomplete physical-cycle solver record")
    if summary["newton_calls"] != end_cycle or summary["relaxed_accepts"]:
        raise ValueError("missing Newton call or relaxed linear acceptance")
    summary["cycles"] = end_cycle
    summary["status"] = "passed"
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tlim = 1888.84724652487 if args.case_dir.name == "static_equilibrium" \
           else 906.75278
    result = audit(args.case_dir, tlim)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("status", "cycles", "newton_iterations",
                       "fgmres_iterations", "peak_rank_rss_mib")}, indent=2))


if __name__ == "__main__":
    main()
