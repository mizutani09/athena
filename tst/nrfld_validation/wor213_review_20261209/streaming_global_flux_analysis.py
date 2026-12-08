#!/usr/bin/env python3
"""Summarize actual lagged face flux and open-boundary energy ledger at all steps."""
import argparse
import csv
import glob
import json
import math
from pathlib import Path
import re

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = 2.99792458e10
AREA = 6.25 * 6.25
N = 128


def fields(path):
    with h5py.File(path) as h:
        names = [x.decode() for x in h.attrs["VariableNames"]]
        a = h["user_out_var"][:]
        er = np.empty(N)
        for block, loc in enumerate(h["LogicalLocations"]):
            xindex = int(loc[0]) * a.shape[-1]
            er[xindex:xindex+a.shape[-1]] = a[names.index("Erad"), block, 0, 0]
        return er, int(h.attrs["NumCycles"]), float(h.attrs["Time"])


def log_data(path, steps):
    energy = np.full((steps, 3), np.nan)
    boundary = np.zeros((steps, 2))
    block_faces = np.zeros((steps, 2))
    with open(path) as f:
        for line in f:
            if line.startswith("[NR_ENERGY_LEDGER]"):
                d = dict(re.findall(r"(\w+)=([\d.eE+-]+)", line))
                n = int(d["cycle"])
                energy[n] = [float(d[k]) for k in
                             ("radiation_delta", "diffusion_delta", "balance")]
            elif line.startswith("[NR_INTERFACE_LEDGER]"):
                d = dict(re.findall(r"(\w+)=([\d.eE+-]+)", line))
                n = int(d["cycle"])
                if float(d["x1min"]) == 0:
                    boundary[n, 0] += float(d["xminus_delta"])
                    block_faces[n, 0] += 1
                if float(d["x1max"]) == 100:
                    boundary[n, 1] += float(d["xplus_delta"])
                    block_faces[n, 1] += 1
    if np.isnan(energy).any() or np.any(block_faces != 1):
        raise RuntimeError(f"missing per-step ledger in {path}")
    return energy, boundary


def stage_data(directory, steps):
    er = np.full((steps, N), np.nan)
    dx = np.full((steps, N), np.nan)
    dplus = np.full((steps, N), np.nan)
    dminus = np.full((steps, N), np.nan)
    x = np.full((steps, N), np.nan)
    time = np.full(steps, np.nan)
    dt = np.full(steps, np.nan)
    transverse_spread = 0.0
    initial = np.full(N, np.nan)
    count = np.zeros((steps, N), dtype=np.uint8)
    paths = sorted(glob.glob(str(directory / "output" / "fld_stages*.csv")))
    if not paths:
        raise RuntimeError(f"missing stage CSV in {directory}")
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["phase"] == "before_step" and row["cycle"] == "0":
                    pos = float(row["x"])
                    width = float(row["dx"])
                    index = int(round(pos / width - .5))
                    initial[index] = float(row["Er"])
                if row["phase"] != "after_implicit":
                    continue
                cycle = int(row["cycle"])
                pos = float(row["x"])
                width = float(row["dx"])
                index = int(round(pos / width - .5))
                if not 0 <= index < N or count[cycle, index]:
                    raise RuntimeError(f"duplicate/out-of-range sample {path}:{cycle}:{index}")
                count[cycle, index] = 1
                er[cycle, index] = float(row["Er"])
                dx[cycle, index] = width
                dplus[cycle, index] = float(row["D_xp_implicit"])
                dminus[cycle, index] = float(row["D_xm_implicit"])
                x[cycle, index] = pos
                time[cycle] = float(row["time"])
                dt[cycle] = float(row["dt"])
                transverse_spread = max(transverse_spread,
                    float(row["Er_transverse_max"]) -
                    float(row["Er_transverse_min"]))
    if (np.any(count != 1) or np.isnan(er).any() or np.isnan(dplus).any()
            or np.isnan(initial).any()):
        raise RuntimeError(f"incomplete stage diagnostics: {directory}")
    return er, dx, dplus, dminus, x, time, dt, transverse_spread, initial


def analyze(case, root, base):
    directory = root / case
    output = directory / "output"
    final_path = sorted(output.glob("*.uov_x_final.*.athdf"))[-1]
    initial_path = sorted(output.glob("*.uov_x_final.*.athdf"))[0]
    final_er, steps, final_time = fields(final_path)
    initial_er, _, _ = fields(initial_path)
    base_dir = (base / "streaming_c10_pilot" / "cases" / "n128_d0p1"
                if case == "d0p1" else base / "streaming_courant_sweep" /
                "cases" / f"n128_{case}")
    base_final = sorted(base_dir.glob("**/*.uov_x_final.*.athdf"))[-1]
    base_er, base_steps, base_time = fields(base_final)
    if steps != base_steps or final_time != base_time or not np.array_equal(final_er, base_er):
        raise RuntimeError(f"diagnostic run differs from fixed-source baseline: {case}")
    er, dx, dplus, dminus, x, time, dt, spread, initial_stage = stage_data(directory, steps)
    # Athena's archived uov HDF is float32, while the stage CSV is double.
    if not np.allclose(er[-1], final_er, rtol=1e-7, atol=1e-8):
        raise RuntimeError(f"final stage vs HDF mismatch: {case}")
    if not np.allclose(initial_stage, initial_er, rtol=1e-7, atol=1e-8):
        raise RuntimeError(f"initial stage vs HDF mismatch: {case}")
    if np.max(np.abs(dplus[:, :-1] - dminus[:, 1:])) > 1e-10 * np.max(dplus):
        raise RuntimeError(f"stored face D mismatch: {case}")
    ef = .5 * (er[:, :-1] + er[:, 1:])
    grad = (er[:, 1:] - er[:, :-1]) / dx[:, :-1]
    flux = -dplus[:, :-1] * grad
    factor = np.abs(flux) / (C * ef)
    energy, boundary = log_data(directory / "run.log", steps)
    radiation_change = float(np.sum(er[-1]-initial_stage) * dx[0, 0] * AREA)
    ledger_change = float(np.sum(energy[:, 0]))
    boundary_change = float(np.sum(boundary))
    if abs(radiation_change-ledger_change) > 1e-9 * max(1, abs(ledger_change)):
        raise RuntimeError(f"HDF and ledger energy difference: {case}")
    if abs(boundary_change-ledger_change) > 1e-9 * max(1, abs(ledger_change)):
        raise RuntimeError(f"boundary face and ledger difference: {case}")
    if spread > 1e-10:
        raise RuntimeError(f"transverse variation affects 1D sample: {case}")
    rows = []
    early_faces = []
    for cycle in range(steps):
        if cycle < 3:
            for j in range(N - 1):
                early_faces.append({"case": case, "cycle": cycle,
                                    "x_face_cm": float(x[cycle, j] + .5 * dx[cycle, j]),
                                    "E_face_arithmetic": float(ef[cycle, j]),
                                    "lagged_D_cm2_s": float(dplus[cycle, j]),
                                    "updated_gradient": float(grad[cycle, j]),
                                    "actual_diffusion_flux": float(flux[cycle, j]),
                                    "actual_abs_F_over_cE": float(factor[cycle, j])})
        j = int(np.argmax(factor[cycle]))
        active = ef[cycle] > .01
        q = factor[cycle, active]
        active_indices = np.where(active)[0]
        j_active = int(active_indices[np.argmax(q)])
        strong = ef[cycle] > .1
        rows.append({"case": case, "cycle": cycle,
                     "time_before_step_s": time[cycle], "dt_s": dt[cycle],
                     "max_factor_all": factor[cycle, j],
                     "max_factor_x_cm": x[cycle, j] + .5 * dx[cycle, j],
                     "E_face_at_max": ef[cycle, j],
                     "faces_over_unity_all": int(np.sum(factor[cycle] > 1)),
                     "max_factor_Eface_gt_0p01": float(np.max(q)),
                     "max_factor_Eface_gt_0p01_x_cm": float(
                         x[cycle, j_active] + .5 * dx[cycle, j_active]),
                     "E_face_at_active_max": float(ef[cycle, j_active]),
                     "faces_over_unity_Eface_gt_0p01": int(np.sum(q > 1)),
                     "max_factor_Eface_gt_0p1": float(np.max(factor[cycle, strong])),
                     "faces_over_unity_Eface_gt_0p1": int(np.sum(factor[cycle, strong] > 1)),
                     "left_boundary_delta": boundary[cycle, 0],
                     "right_boundary_delta": boundary[cycle, 1],
                     "radiation_delta": energy[cycle, 0],
                     "residual": energy[cycle, 2]})
    summary = {"case": case, "steps": steps, "final_time_s": final_time,
               "max_factor_all": max(r["max_factor_all"] for r in rows),
               "max_factor_Eface_gt_0p01": max(r["max_factor_Eface_gt_0p01"] for r in rows),
               "max_factor_Eface_gt_0p1": max(r["max_factor_Eface_gt_0p1"] for r in rows),
               "steps_with_factor_gt_1": int(sum(r["max_factor_all"] > 1 for r in rows)),
               "steps_with_factor_gt_1_Eface_gt_0p01": int(sum(
                   r["max_factor_Eface_gt_0p01"] > 1 for r in rows)),
               "steps_with_factor_gt_1_Eface_gt_0p1": int(sum(
                   r["max_factor_Eface_gt_0p1"] > 1 for r in rows)),
               "worst_step": max(rows, key=lambda r: r["max_factor_all"]),
               "radiation_change_3d": radiation_change,
               "boundary_flux_integral_3d": boundary_change,
               "left_injection_3d": float(np.sum(boundary[:, 0])),
               "right_leakage_3d": float(np.sum(boundary[:, 1])),
               "sum_ledger_residual_3d": float(np.sum(energy[:, 2])),
               "max_abs_step_residual_3d": float(np.max(np.abs(energy[:, 2]))),
               "transverse_spread_max": spread,
               "baseline_final_field_bitwise_equal": True}
    return rows, summary, early_faces


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    all_rows = []
    all_early_faces = []
    summaries = []
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for case, courant in (("d20", .05), ("d10", .1), ("d1", 1), ("d0p1", 10)):
        rows, result, early_faces = analyze(case, a.root, a.base)
        result["C_rad"] = courant
        summaries.append(result)
        all_rows.extend(rows)
        all_early_faces.extend(early_faces)
        t = np.array([x["time_before_step_s"] for x in rows]) * 1e9
        axes[0].plot(t, [x["max_factor_all"] for x in rows], lw=1,
                     label=f"C_rad={courant:g}")
        axes[1].plot(t, [x["max_factor_Eface_gt_0p01"] for x in rows], lw=1)
        print(case, result["max_factor_all"], result["max_factor_Eface_gt_0p01"],
              result["sum_ledger_residual_3d"], flush=True)
    with (a.out / "streaming_every_step_flux.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(all_rows)
    with (a.out / "streaming_early_face_flux.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_early_faces[0]), lineterminator="\n")
        w.writeheader(); w.writerows(all_early_faces)
    (a.out / "streaming_global_summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("max actual |F|/(cE_face), all interior faces")
    axes[1].set_ylabel("max, E_face > 0.01")
    axes[1].set_xlabel("time before implicit step (ns)")
    for ax in axes:
        ax.axhline(1, color="0.3", ls="--", lw=.8)
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out / "streaming_global_flux_factor.pdf")


if __name__ == "__main__":
    main()
