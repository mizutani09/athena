#!/usr/bin/env python3
"""Compare same-grid FLD radiation pressure in/out of the HLLC Riemann solve."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from wor119_saved_shock_phase_audit_20261204 import profile  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    time, x, rho = profile(path, "rho")
    _, _, vel = profile(path, "vel1")
    _, _, press = profile(path, "press")
    return {"file": str(path), "sha256": sha(path), "time_code": time,
            "x": x, "rho": rho, "vel": vel, "press": press}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--variant", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    files = {
        "RadEoS_N4096": args.archive/"reference/cases/r4096/output/rad_eos_ref4096.prim_x_slice.00020.athdf",
        "FLD_baseline_N1024": args.archive/"fld/cases/n1024/output/shock_fld_n1024_full.prim_x_slice.00020.athdf",
        "FLD_no_Riemann_pressure_N1024": args.variant,
    }
    cases = {name: read(path) for name, path in files.items()}
    ref = cases["RadEoS_N4096"]
    base = cases["FLD_baseline_N1024"]
    out = {"cases": {}, "reference_file": ref["file"]}
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    for name, d in cases.items():
        x, rho, vel = d["x"], d["rho"], d["vel"]
        near = (x > .72) & (x < .81)
        vref = np.interp(x, ref["x"], ref["vel"])
        fit = minimize_scalar(lambda shift: np.mean((rho[near]-np.interp(
            x[near]-shift, ref["x"], ref["rho"]))**2),
            bounds=(-.005, .005), method="bounded", options={"xatol": 1e-8})
        vfit = np.interp(x-fit.x, ref["x"], ref["vel"])
        out["cases"][name] = {
            "file": d["file"], "sha256": d["sha256"], "time_code": d["time_code"],
            "velocity_at_x0p78": float(np.interp(.78, x, vel)),
            "local_velocity_L1_from_RadEoS": float(np.mean(np.abs(vel[near]-vref[near]))),
            "local_velocity_L1_after_density_phase_fit": float(np.mean(np.abs(vel[near]-vfit[near]))),
            "density_phase_fit_shift": float(fit.x),
            "local_velocity_L1_from_FLD_baseline": float(np.mean(np.abs(
                vel[near]-np.interp(x[near], base["x"], base["vel"])))),
        }
        axes[0].plot(x, vel, label=name.replace("_", " "), lw=1.4)
        axes[1].plot(x, vel-vref, label=name.replace("_", " "), lw=1.4)
    axes[0].set_ylabel("velocity (code units)")
    axes[1].set_ylabel("velocity minus Rad EoS N4096")
    axes[1].set_xlabel("x (code units)")
    axes[1].axhline(0, color="black", lw=.7)
    axes[1].set_xlim(.72, .81)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=.25)
    axes[1].grid(alpha=.25)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"wor119_pressure_ab.json").write_text(json.dumps(out, indent=2)+"\n")
    fig.savefig(args.out/"wor119_pressure_ab.png", dpi=180)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
