#!/usr/bin/env python3
"""Audit fixed-q Gaussian diffusion across five x resolutions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from wor222_analyze import (CHI, analytic_cell_average, analytic_point,
                            pairs, read_profile, rel_l1, sha)

EXPECTED_N = (32, 64, 128, 256, 512)
T = 0.00781790848120669


def audit(case: Path, nx: int, steps: int, dt: float,
          expected_input_sha: str, origin: str) -> tuple[dict, list[dict]]:
    if not (case/"complete.txt").is_file():
        raise ValueError(f"incomplete case: {case}")
    if sha(case/"input.used") != expected_input_sha:
        raise ValueError(f"input SHA mismatch: {case}")
    log = (case/"stdout.log").read_text()
    nr = [r for r in pairs(log, "[NR] status=") if r.get("stage") == "0"]
    lin = pairs(log, "[LINEAR_FGMRES]")
    if len(nr) != steps or not lin:
        raise ValueError(f"missing solver records: {case}")
    actual_dt = np.asarray([float(r["dt"]) for r in nr])
    if not np.allclose(actual_dt, dt, rtol=1e-12, atol=1e-14):
        raise ValueError(f"CFL cap or variable dt: {case}")
    if abs(float(actual_dt.sum())-T) > 2e-12*T:
        raise ValueError(f"wrong summed time: {case}")
    if any(r.get("status") != "converged" or
           float(r["final_max"]) > 1e-11 for r in nr):
        raise ValueError(f"nonconverged Newton: {case}")
    if any(float(r["relative_residual"]) > float(r["target"]) or
           r.get("breakdown") != "0" for r in lin):
        raise ValueError(f"nonconverged FGMRES: {case}")
    x, er, t, dtype, final = read_profile(case)
    xi, initial, ti, init_dtype, first = read_profile(case, 0)
    if (len(x) != nx or not np.array_equal(x, xi) or ti != 0 or
            dtype != "float64" or init_dtype != dtype or
            abs(t-T) > 2e-12*T):
        raise ValueError(f"HDF grid/precision/time mismatch: {case}")
    if not np.all(np.isfinite(er)) or np.min(er) <= 0:
        raise ValueError(f"invalid radiation profile: {case}")
    dx = 1/nx
    point = analytic_point(x, T)
    cell = analytic_cell_average(x, dx, T)
    q = CHI * float(np.median(actual_dt)) / dx**2
    if not math.isclose(q, 0.5, rel_tol=2e-12):
        raise ValueError(f"wrong actual diffusion number {q}: {case}")
    row = {
        "nx": nx, "dx": dx, "q_actual": q, "steps": steps,
        "dt_requested": dt, "dt_min": float(np.min(actual_dt)),
        "dt_max": float(np.max(actual_dt)), "time_hdf": t,
        "origin": origin, "mpi_ranks": 4 if nx == 32 else 8,
        "analytic_point_l1": rel_l1(er, point),
        "analytic_cell_average_l1": rel_l1(er, cell),
        "point_vs_cell_average_l1": rel_l1(point, cell),
        "initial_point_sampling_l1": rel_l1(initial, analytic_point(x, 0.0)),
        "radiation_min": float(np.min(er)),
        "max_nr_iterations": max(int(r["iterations"]) for r in nr),
        "max_nr_final_max": max(float(r["final_max"]) for r in nr),
        "fgmres_iterations": sum(int(r["iterations"]) for r in lin),
        "max_true_linear_residual": max(float(r["relative_residual"])
                                        for r in lin),
        "input_sha256": expected_input_sha,
        "initial_hdf_sha256": sha(first),
        "final_hdf_sha256": sha(final),
    }
    profile = [dict(nx=nx, x=float(xx), E_rad=float(ee),
                    analytic_point=float(pp), analytic_cell_average=float(cc))
               for xx, ee, pp, cc in zip(x, er, point, cell)]
    return row, profile


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("new_spatial_run", type=Path)
    p.add_argument("old_q05_case", type=Path)
    p.add_argument("old_q05_input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = list(csv.DictReader((a.new_spatial_run/"manifest.csv").open()))
    rows = []
    profiles = []
    for n in EXPECTED_N:
        if n == 512:
            case = a.old_q05_case
            inp_sha = sha(a.old_q05_input)
            if inp_sha != sha(case/"input.used"):
                raise ValueError("old q=0.5 input mismatch")
            steps = 2560
            origin = "WOR-222 XD job 359771"
        else:
            spec = next(r for r in manifest if r["case"] == f"nx{n}_q0p5")
            case = a.new_spatial_run/("case_"+spec["case"])
            inp_sha = spec["input_sha256"]
            steps = int(spec["steps"])
            origin = "WOR-228 new"
        row, profile = audit(case, n, steps, T/steps, inp_sha, origin)
        rows.append(row)
        profiles.extend(profile)
    if len(rows) != 5:
        raise ValueError("missing spatial resolution")
    for i, row in enumerate(rows):
        if i == 0:
            row["point_pairwise_order"] = float("nan")
            row["cell_average_pairwise_order"] = float("nan")
            continue
        prior = rows[i-1]
        for error, key in (("analytic_point_l1", "point_pairwise_order"),
                           ("analytic_cell_average_l1", "cell_average_pairwise_order")):
            row[key] = math.log(prior[error]/row[error]) / math.log(2)
    for name, data in (("spatial_metrics.csv", rows),
                       ("spatial_profiles.csv", profiles)):
        with (a.output/name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    summary = {
        "source_commit": "54494e9ee31c8abf87e2a7b9429748516383dd5d",
        "source_tree": "62db17d416cd7f2e733b134d95f939a7c33746cf",
        "final_time_code": T,
        "q_target": 0.5,
        "point_global_fit_order": float(np.polyfit(
            np.log([r["dx"] for r in rows]),
            np.log([r["analytic_point_l1"] for r in rows]), 1)[0]),
        "cell_average_global_fit_order": float(np.polyfit(
            np.log([r["dx"] for r in rows]),
            np.log([r["analytic_cell_average_l1"] for r in rows]), 1)[0]),
        "spatial_metrics_sha256": sha(a.output/"spatial_metrics.csv"),
        "spatial_profiles_sha256": sha(a.output/"spatial_profiles.csv"),
    }
    (a.output/"spatial_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    for r in rows:
        print(r["nx"], r["steps"], r["q_actual"],
              r["analytic_point_l1"], r["analytic_cell_average_l1"],
              r["point_pairwise_order"])


if __name__ == "__main__":
    main()
