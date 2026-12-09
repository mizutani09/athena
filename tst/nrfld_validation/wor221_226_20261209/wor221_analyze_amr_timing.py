#!/usr/bin/env python3
"""Reduce a five-repeat, ten-timed-step fixed-AMR solver comparison.

Usage: wor221_analyze_amr_timing.py RAW_JOB_DIRECTORY
"""
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path


root = Path(sys.argv[1])
out = Path(__file__).resolve().parent / "wor221_amr_timing_results"
out.mkdir(exist_ok=True)
assert (root / "complete.txt").exists(), "incomplete Slurm job"
methods = ("fgmres_none", "fgmres_mg", "mg")
fields = lambda line: dict(re.findall(r"([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)", line))
rows = []
for rep in range(1, 6):
    for method in methods:
        case = root / f"{rep}_{method}"
        assert (case / "complete.txt").exists(), case
        perf = [json.loads(p.read_text()) for p in (case / "output").glob("performance_rank*.json")]
        assert len(perf) == 8, (case, len(perf))
        for item in perf:
            steps = item["steps"]
            assert len(steps) == 10 and [s["cycle"] for s in steps] == list(range(1, 11))
            assert all(s["global_cells"] == 36 * 8**3 and s["dt"] > 0 for s in steps)
            assert all(s["newton_reason"] == "converged" for s in steps)
            assert all(max(s["newton_l2"], s["newton_max"]) <= 1e-10 for s in steps)
        log = (case / "stdout.log").read_text(errors="replace").splitlines()
        nr = [fields(s) for s in log if s.startswith("[NR] status=") and "stage=0" in s]
        linear = [fields(s) for s in log if s.startswith("[LINEAR_FGMRES] ")]
        assert len(nr) == 11 and all(s["status"] == "converged" for s in nr), case
        assert [int(s["cycle"]) for s in nr] == list(range(11)), case
        if method == "mg":
            assert not linear, case
        else:
            assert len(linear) >= 11, case
            assert all(math.isfinite(float(s["relative_residual"]))
                       and float(s["relative_residual"]) <= float(s["target"])
                       for s in linear), case
        final_time = float(nr[-1]["time"]) + float(nr[-1]["dt"])
        times = [float(s["dt"]) for s in nr]
        assert math.isclose(final_time, sum(times), rel_tol=1e-12), case
        assert all(item["wall_seconds"] > 0 for item in perf), case
        rows.append(dict(repeat=rep, method=method, mpi_ranks=8, active_cells=36*8**3,
                         measured_steps=10, final_time=final_time,
                         wall_per_step_s=max(item["wall_seconds"] for item in perf)/10,
                         implicit_per_step_s=max(item["seconds"]["fld_solve"] for item in perf)/10,
                         peak_newton_iterations=max(int(s["iterations"]) for s in nr),
                         total_fgmres_iterations=sum(int(s["iterations"]) for s in linear),
                         max_true_linear_residual=max((float(s["relative_residual"]) for s in linear), default=float("nan")),
                         peak_nonlinear_max=max(float(s["final_max"]) for s in nr),
                         backup_events=sum(any(term in s for term in (
                             "[NR_BACKWARD_RETRY]", "[NR_TANGENTIAL_FULL_RETRY]",
                             "[NR_TANGENTIAL_DIRECTION_REJECTED]", "[NR_RELAXED]")) for s in log)))

for rep in range(1, 6):
    sample = [r for r in rows if r["repeat"] == rep]
    assert max(r["final_time"] for r in sample)-min(r["final_time"] for r in sample) < 1e-12

with (out / "wor221_amr_timing_runs.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = []
for method in methods:
    selected = [r for r in rows if r["method"] == method]
    wall = [r["wall_per_step_s"] for r in selected]
    implicit = [r["implicit_per_step_s"] for r in selected]
    summary.append(dict(method=method, independent_processes=len(selected),
                        wall_median_s_per_step=statistics.median(wall),
                        wall_min_s_per_step=min(wall), wall_max_s_per_step=max(wall),
                        implicit_median_s_per_step=statistics.median(implicit),
                        implicit_min_s_per_step=min(implicit),
                        implicit_max_s_per_step=max(implicit),
                        final_time_min=min(r["final_time"] for r in selected),
                        final_time_max=max(r["final_time"] for r in selected),
                        backup_events=sum(r["backup_events"] for r in selected),
                        max_true_linear_residual=max((r["max_true_linear_residual"] for r in selected
                                                      if math.isfinite(r["max_true_linear_residual"])), default=float("nan")),
                        peak_nonlinear_max=max(r["peak_nonlinear_max"] for r in selected)))
with (out / "wor221_amr_timing_summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
for row in summary:
    print(row)
