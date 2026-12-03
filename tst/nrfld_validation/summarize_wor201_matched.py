#!/usr/bin/env python3
"""Summarize an XD WOR-201 matched MHD and MHD+FLD batch without timing setup as steps."""

import json
import re
import statistics
import sys
from pathlib import Path


def parse_solver_log(path, warmup):
    groups = {}
    pending = []
    statuses = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("[LINEAR_FGMRES] "):
            match = re.search(r"iterations=(\d+)", line)
            if match:
                pending.append(int(match.group(1)))
        elif line.startswith("[NR] "):
            cycle = re.search(r"\bcycle=(\d+)", line)
            status = re.search(r"\bstatus=([^ ]+)", line)
            if cycle and status:
                c = int(cycle.group(1))
                # cycle 0 may contain a separate dt-zero initialization.
                if status.group(1) != "dt_zero_initialization":
                    groups.setdefault(c, []).extend(pending)
                    statuses[c] = status.group(1)
                    pending = []
    timed = {c: values for c, values in groups.items() if c >= warmup}
    return {
        "fgmres_calls_timed": sum(len(x) for x in timed.values()),
        "fgmres_iterations_timed": sum(map(sum, timed.values())),
        "fgmres_by_cycle": {str(k): v for k, v in timed.items()},
        "newton_statuses_timed": {str(k): v for k, v in statuses.items() if k >= warmup},
        "unassigned_fgmres_iterations": sum(pending),
    }


def one_run(path, variant, ranks, rep):
    rank_rows = [json.loads((path / f"performance_rank{i}.json").read_text())
                 for i in range(ranks)]
    max_row = max(rank_rows, key=lambda row: row["wall_seconds"])
    steps = max_row["steps"]
    assert len(steps) == 15, (path, len(steps))
    assert all(len(row["steps"]) == 15 for row in rank_rows)
    assert all(step["global_cells"] == ranks * 64**3 for step in steps)
    dt = [step["dt"] for step in steps]
    assert all(abs(value - 1e-5) < 1e-11 for value in dt), (path, dt)
    rss = []
    elapsed = []
    for i in range(ranks):
        resource = (path / f"resources_rank{i}.txt").read_text()
        rss.append(int(re.search(r"maxrss_kb=(\d+)", resource).group(1)))
        elapsed.append(float(re.search(r"elapsed_s=([0-9.]+)", resource).group(1)))
    wall = max_row["wall_seconds"]
    seconds = max_row["seconds"]
    solver = parse_solver_log(path / "stdout.log", warmup=1)
    assert solver["unassigned_fgmres_iterations"] == 0, path
    if variant == "mhd_fld":
        assert solver["fgmres_calls_timed"] > 0, (path, solver)
        assert all(step["newton_reason"] == "converged" for step in steps), path
    final_times = re.findall(r"^time=([0-9.eE+-]+) cycle=16$",
                             (path / "stdout.log").read_text(errors="replace"), re.M)
    assert len(final_times) == 1, (path, final_times)
    return {
        "variant": variant, "ranks": ranks, "rep": rep,
        "source": str(path), "timed_steps": len(steps),
        "total_steps_including_warmup": 16,
        "mean_dt": statistics.mean(dt), "physical_time_timed": sum(dt),
        "physical_time_total": float(final_times[0]),
        "active_cells_per_step": ranks * 64**3,
        "wall_window_s": wall,
        "wall_per_step_s": wall / len(steps),
        "wall_per_cell_update_s": wall / (len(steps) * ranks * 64**3),
        "cell_updates_per_s": len(steps) * ranks * 64**3 / wall,
        "node_hour_per_timed_physical_interval": wall / 3600.0,
        "elapsed_with_setup_s": max(elapsed),
        "maxrss_kb": max(rss),
        "newton_iterations_timed": (sum(step["newton_iterations"] for step in steps)
                                     if variant == "mhd_fld" else 0),
        "max_true_nonlinear_residual": (
            max(max(step["newton_l2"], step["newton_max"]) for step in steps)
            if variant == "mhd_fld" else None),
        "phase_s_on_max_wall_rank": seconds,
        "implicit_solve_share_percent": 100 * seconds["fld_solve"] / wall,
        "all_fld_phases_share_percent": 100 * sum(seconds[k] for k in
            ("fld_prepare", "fld_solve", "fld_sync", "fld_finish")) / wall,
        **solver,
    }


def aggregate(rows):
    names = ("wall_per_step_s", "wall_per_cell_update_s", "cell_updates_per_s",
             "wall_window_s", "elapsed_with_setup_s", "maxrss_kb", "mean_dt",
             "physical_time_timed", "newton_iterations_timed",
             "fgmres_iterations_timed", "fgmres_calls_timed",
             "implicit_solve_share_percent", "all_fld_phases_share_percent",
             "max_true_nonlinear_residual")
    out = {"repeats": len(rows)}
    for name in names:
        values = [row[name] for row in rows]
        out[name] = ({"median": None, "min": None, "max": None}
                     if all(value is None for value in values) else
                     {"median": statistics.median(values),
                      "min": min(values), "max": max(values)})
    return out


def main(root):
    runs = []
    summary = {}
    for ranks in (1, 8):
        summary[str(ranks)] = {}
        by_variant = {}
        for variant in ("mhd", "mhd_fld"):
            rows = [one_run(root / f"{variant}_p{ranks}_r{rep}", variant, ranks, rep)
                    for rep in range(3)]
            runs.extend(rows)
            by_variant[variant] = rows
            summary[str(ranks)][variant] = aggregate(rows)
        a = summary[str(ranks)]["mhd"]
        b = summary[str(ranks)]["mhd_fld"]
        summary[str(ranks)]["mhd_fld_over_mhd_per_step"] = (
            b["wall_per_step_s"]["median"] / a["wall_per_step_s"]["median"])
        summary[str(ranks)]["mhd_fld_over_mhd_same_physical_time"] = (
            b["wall_window_s"]["median"] / a["wall_window_s"]["median"])
        # The benchmark's fixed user dt means both ratios cover the same 0.00015 code-time.
    (root / "raw_runs.json").write_text(json.dumps(runs, indent=2) + "\n")
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({n: summary[n]["mhd_fld_over_mhd_same_physical_time"]
                      for n in summary}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
