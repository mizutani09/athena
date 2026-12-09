#!/usr/bin/env python3
"""Audit and combine q=.25,.5,1,2 Gaussian diffusion spatial series."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wor222_analyze import (CHI, analytic_cell_average, analytic_point,
                            pairs, read_profile, rel_l1, sha)

T = 0.00781790848120669
Q_LABELS = ((.25, "0p25"), (.5, "0p5"), (1., "1"), (2., "2"))
OLD_SHA = {
    .25: "5c683345edd28aa03051eb311d484eb41b591c3de7553bcca592edc784cbe68e",
    1.: "4179efe644e9d7af6c7335dd87fa07269664f323b8d2352d840f8670295a5cba",
    2.: "179d80042cc5387459ddccf5aa11d64ee95bb5d2e60d70491ef0e48e916c51b8",
}


def audit(case: Path, n: int, q_target: float, steps: int,
          expected_sha: str, origin: str) -> tuple[dict, list[dict]]:
    if not (case / "complete.txt").is_file():
        raise ValueError(f"incomplete case: {case}")
    if sha(case / "input.used") != expected_sha:
        raise ValueError(f"input mismatch: {case}")
    log = (case / "stdout.log").read_text()
    nr = [r for r in pairs(log, "[NR] status=") if r.get("stage") == "0"]
    lin = pairs(log, "[LINEAR_FGMRES]")
    if len(nr) != steps or not lin:
        raise ValueError(f"solver records missing: {case}")
    dts = np.array([float(r["dt"]) for r in nr])
    dt = T / steps
    if not np.allclose(dts, dt, rtol=1e-12, atol=1e-14):
        raise ValueError(f"variable dt or CFL cap: {case}")
    if abs(float(dts.sum()) - T) > 2e-12*T:
        raise ValueError(f"wrong summed time: {case}")
    if (any(r.get("status") != "converged" or
            float(r["final_max"]) > 1e-11 for r in nr) or
            any(float(r["relative_residual"]) > float(r["target"]) or
                r.get("breakdown") != "0" for r in lin)):
        raise ValueError(f"nonconverged solver: {case}")
    exceptional_linear_flags = ("precision_floor_accept", "inexact_accept",
                                "stagnation_stop", "roundoff_accepted")
    if any(r.get(flag) != "0" for r in lin for flag in exceptional_linear_flags):
        raise ValueError(f"exceptional linear acceptance: {case}")
    if any(token in log for token in ("accepted_relaxed", "backtracking_exhausted",
                                      "FATAL")):
        raise ValueError(f"fallback or fatal: {case}")
    x, er, t, dtype, final = read_profile(case)
    xi, initial, ti, initial_dtype, first = read_profile(case, 0)
    if (len(x) != n or not np.array_equal(x, xi) or ti != 0 or
            dtype != "float64" or initial_dtype != dtype or
            abs(t-T) > 2e-12*T):
        raise ValueError(f"HDF grid/time/precision mismatch: {case}")
    if not np.all(np.isfinite(er)) or np.min(er) <= 0:
        raise ValueError(f"nonpositive radiation: {case}")
    dx = 1/n
    q_actual = CHI * float(np.median(dts)) / dx**2
    if not math.isclose(q_actual, q_target, rel_tol=2e-12):
        raise ValueError(f"wrong q: {case}: {q_actual}")
    point = analytic_point(x, T)
    cell = analytic_cell_average(x, dx, T)
    row = dict(q=q_target, nx=n, dx=dx, steps=steps, dt=dt,
               q_actual=q_actual, dt_min=float(dts.min()),
               dt_max=float(dts.max()), final_time_hdf=t, origin=origin,
               mpi_ranks=4 if n == 32 else 8,
               analytic_point_l1=rel_l1(er, point),
               analytic_cell_average_l1=rel_l1(er, cell),
               point_vs_cell_average_l1=rel_l1(point, cell),
               initial_point_sampling_l1=rel_l1(initial, analytic_point(x, 0)),
               radiation_min=float(np.min(er)),
               max_nr_iterations=max(int(r["iterations"]) for r in nr),
               max_nr_final_max=max(float(r["final_max"]) for r in nr),
               fgmres_iterations=sum(int(r["iterations"]) for r in lin),
               max_true_linear_residual=max(float(r["relative_residual"])
                                            for r in lin),
               input_sha256=expected_sha, initial_hdf_sha256=sha(first),
               final_hdf_sha256=sha(final))
    profile = [dict(q=q_target, nx=n, x=float(xx), E_rad=float(ee),
                    analytic_point=float(pp), analytic_cell_average=float(cc))
               for xx, ee, pp, cc in zip(x, er, point, cell)]
    return row, profile


def write_csv(path: Path, data: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("new_run", type=Path)
    p.add_argument("old_runs", type=Path,
                   help="local wor221_226_runs_20261209 directory")
    p.add_argument("q05_run", type=Path,
                   help="local WOR-228 spatial_q05_job360761 directory")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = {r["case"]: r for r in csv.DictReader(
        (a.new_run / "manifest.csv").open())}
    q05_manifest = {r["case"]: r for r in csv.DictReader(
        (a.q05_run / "manifest.csv").open())}
    rows, profiles = [], []
    for q, label in Q_LABELS:
        resolutions = (64, 128, 256, 512) if q == 2 else (32, 64, 128, 256, 512)
        for n in resolutions:
            if q == .5:
                if n == 512:
                    case = a.old_runs / "wor222_sweep_job359771/case_q0p5"
                    origin = "WOR-222 job359771"
                    steps = 2560
                    expected_sha = "30ba5bcd0f3ca5a72b5312d28286056ce8fc5796377f81f99edaa36f08f8d5a6"
                else:
                    case = a.q05_run / f"case_nx{n}_q0p5"
                    origin = "WOR-228 job360761"
                    spec = q05_manifest[f"nx{n}_q0p5"]
                    steps = int(spec["steps"])
                    expected_sha = spec["input_sha256"]
            elif n == 512:
                if q == .25:
                    case = a.old_runs / "wor222_q0p25_job359820"
                    origin = "WOR-222 job359820"
                else:
                    case = a.old_runs / f"wor222_sweep_job359771/case_q{label}"
                    origin = "WOR-222 job359771"
                steps = {0.25: 5120, 1.: 1280, 2.: 640}[q]
                expected_sha = OLD_SHA[q]
            else:
                key = f"nx{n}_q{label}"
                spec = manifest[key]
                case = a.new_run / f"case_{key}"
                steps = int(spec["steps"])
                expected_sha = spec["input_sha256"]
                origin = "WOR-228 fixed-q extension"
            row, profile = audit(case, n, q, steps, expected_sha, origin)
            rows.append(row)
            profiles.extend(profile)
    fits = {}
    for q, _ in Q_LABELS:
        group = [r for r in rows if r["q"] == q]
        for i, row in enumerate(group):
            row["point_pairwise_order"] = (float("nan") if i == 0 else
                math.log(group[i-1]["analytic_point_l1"] / row["analytic_point_l1"], 2))
            row["cell_pairwise_order"] = (float("nan") if i == 0 else
                math.log(group[i-1]["analytic_cell_average_l1"] /
                         row["analytic_cell_average_l1"], 2))
        fits[str(q)] = {
            "resolutions": [r["nx"] for r in group],
            "point_fit_order": float(np.polyfit(
                np.log([r["dx"] for r in group]),
                np.log([r["analytic_point_l1"] for r in group]), 1)[0]),
            "cell_fit_order": float(np.polyfit(
                np.log([r["dx"] for r in group]),
                np.log([r["analytic_cell_average_l1"] for r in group]), 1)[0]),
        }
    write_csv(a.output / "fixedq_metrics.csv", rows)
    write_csv(a.output / "fixedq_profiles.csv", profiles)
    summary = dict(source_commit="54494e9ee31c8abf87e2a7b9429748516383dd5d",
                   source_tree="62db17d416cd7f2e733b134d95f939a7c33746cf",
                   binary_sha256="3d35f222a4074024211e5eb57990688aee700745edd5c9c057f0ded4fa7602f4",
                   final_time_code=T, fits=fits,
                   missing_q2_nx32="2.5 equal steps; excluded from strict fixed-q series",
                   metrics_sha256=sha(a.output / "fixedq_metrics.csv"),
                   profiles_sha256=sha(a.output / "fixedq_profiles.csv"))
    (a.output / "fixedq_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(fits, indent=2))


if __name__ == "__main__":
    main()
