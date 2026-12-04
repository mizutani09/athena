#!/usr/bin/env python3
"""Saved WOR-119 late-shock phase, velocity-shape and diffusion-scale audit."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profile(path, field):
    with h5py.File(path) as f:
        names = [s.decode() for s in f.attrs["VariableNames"]]
        x = f["x1v"][:].reshape(-1)
        y = f["prim"][names.index(field), :, 0, 0, :].reshape(-1)
        order = np.argsort(x)
        return float(f.attrs["Time"]), x[order].astype(float), y[order].astype(float)


def case(root, label):
    directory = (root/"reference/cases/r4096/output" if label == "reference"
                 else root/f"fld/cases/{label}/output")
    path = next(directory.glob("*.prim_x_slice.00020.athdf"))
    t, x, rho = profile(path, "rho")
    _, _, velocity = profile(path, "vel1")
    return {"file": str(path), "sha256": sha256(path), "time_code": t,
            "x": x, "rho": rho, "velocity": velocity}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    ref = case(args.archive, "reference")
    candidates = ["n512", "n512_cfl0p015", "n1024", "n1024_cfl0p015"]
    result = {"reference_file": ref["file"],
              "reference_sha256": ref["sha256"], "cases": {}}
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(ref["x"], ref["velocity"], color="black", lw=2,
            label="Rad EoS N4096")
    for label in candidates:
        d = case(args.archive, label)
        x, rho, velocity = d["x"], d["rho"], d["velocity"]
        near = (x > .72) & (x < .81)
        def density_score(shift):
            target = np.interp(x[near]-shift, ref["x"], ref["rho"])
            return float(np.mean((rho[near]-target)**2))
        fit = minimize_scalar(density_score, bounds=(-.005,.005),
                              method="bounded", options={"xatol": 1e-8})
        shifted = np.interp(x-fit.x, ref["x"], ref["velocity"])
        unshifted = np.interp(x, ref["x"], ref["velocity"])
        all_l1 = float(np.mean(np.abs(velocity-unshifted)))
        local_l1 = float(np.mean(np.abs(velocity[near]-unshifted[near])))
        result["cases"][label] = {
            "file": d["file"], "sha256": d["sha256"],
            "time_code": d["time_code"], "dx_code": float(np.median(np.diff(x))),
            "density_fitted_shift_code": float(fit.x),
            "density_score_reduction": float(1-fit.fun/density_score(0)),
            "velocity_all_l1_unshifted_code": all_l1,
            "velocity_all_l1_after_density_shift_code":
                float(np.mean(np.abs(velocity-shifted))),
            "velocity_local_l1_unshifted_code": local_l1,
            "velocity_local_l1_after_density_shift_code":
                float(np.mean(np.abs(velocity[near]-shifted[near]))),
            "velocity_at_x_0p78_code": float(np.interp(.78, x, velocity)),
        }
        ax.plot(x, velocity, label=label, lw=1.35)
    c_code, sigma_r_code = 2997.92, 1e10
    diffusion_length_code = np.sqrt(2*c_code/(3*sigma_r_code)*.1)
    result["fixed_limiter_diffusion_scale"] = {
        "c_code": c_code, "sigma_R_code": sigma_r_code,
        "time_code": .1,
        "sqrt_2Dt_code": float(diffusion_length_code),
        "sqrt_2Dt_cm": float(diffusion_length_code*100),
        "sqrt_2Dt_in_N1024_cells": float(diffusion_length_code*1024),
        "source": "Archived n1024/problem_parameters.txt; D=c/(3 sigma_R).",
        "caveat": ("A continuum diffusion-length scale, not a bound on every "
                   "difference between the FLD and Rad EoS equations or on "
                   "shock capture.")
    }
    result["reference_velocity_at_x_0p78_code"] = float(np.interp(
        .78, ref["x"], ref["velocity"]))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"wor119_saved_shock_phase_results.json").write_text(
        json.dumps(result, indent=2)+"\n")
    ax.set_xlim(.74, .805)
    ax.set_ylim(-.1, 2.4)
    ax.set_xlabel("x (code units)")
    ax.set_ylabel("velocity (code units)")
    ax.set_title("WOR-119 late right shock at t=0.1")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out/"wor119_saved_shock_phase.png", dpi=170)


if __name__ == "__main__":
    main()
