#!/usr/bin/env python3
"""Compare reduced-transverse WOR-119 source/pressure controls with full archive."""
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


def read(file):
    t, x, rho = profile(file, "rho")
    _, _, vel = profile(file, "vel1")
    _, _, press = profile(file, "press")
    return {"file": str(file), "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "time": t, "x": x, "rho": rho, "vel": vel, "press": press}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--candidate-full", type=Path)
    p.add_argument("--old-thin", type=Path, required=True)
    p.add_argument("--pressure-off", type=Path)
    p.add_argument("--index", type=int, choices=(3, 6, 8, 10, 20), required=True)
    p.add_argument("--window", type=float, nargs=2, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    index = f"{a.index:05d}"
    paths = {
        "RadEoS_N4096": a.archive/f"reference/cases/r4096/output/rad_eos_ref4096.prim_x_slice.{index}.athdf",
        "old_full_N1024": a.archive/f"fld/cases/n1024/output/shock_fld_n1024_full.prim_x_slice.{index}.athdf",
        "old_thin_N1024": a.old_thin,
        "candidate_thin_N1024": a.candidate,
    }
    if a.pressure_off:
        paths["candidate_pressure_off_N1024"] = a.pressure_off
    if a.candidate_full:
        paths["candidate_full_N1024"] = a.candidate_full
    cases = {key: read(path) for key, path in paths.items()}
    reference, old_full = cases["RadEoS_N4096"], cases["old_full_N1024"]
    rows = {}
    for key, d in cases.items():
        x, rho, vel = d["x"], d["rho"], d["vel"]
        near = (x > a.window[0]) & (x < a.window[1])
        vref = np.interp(x, reference["x"], reference["vel"])
        fit = minimize_scalar(lambda shift: np.mean((rho[near]-np.interp(
            x[near]-shift, reference["x"], reference["rho"]))**2),
            bounds=(-.005,.005), method="bounded", options={"xatol":1e-8})
        vfit = np.interp(x-fit.x, reference["x"], reference["vel"])
        vold = np.interp(x, old_full["x"], old_full["vel"])
        rows[key] = {"file": d["file"], "sha256": d["sha256"],
                     "time_code": d["time"], "n": len(x),
                     "local_velocity_L1_from_RadEoS": float(np.mean(np.abs(vel[near]-vref[near]))),
                     "local_velocity_L1_after_density_phase_fit": float(np.mean(np.abs(vel[near]-vfit[near]))),
                     "density_phase_fit_shift": float(fit.x),
                     "local_velocity_L1_from_old_full": float(np.mean(np.abs(vel[near]-vold[near]))),
                     "whole_velocity_L1_from_old_full": float(np.mean(np.abs(vel-vold))),
                     "velocity_at_x0p78": float(np.interp(.78,x,vel))}
    pairs = {}
    pair_names = [
        ("old_thin_N1024", "candidate_thin_N1024"),
        ("old_thin_N1024", "old_full_N1024"),
        ("candidate_thin_N1024", "old_full_N1024"),
    ]
    if a.pressure_off:
        pair_names.append(("candidate_pressure_off_N1024", "candidate_thin_N1024"))
    if a.candidate_full:
        pair_names.extend([
            ("candidate_full_N1024", "candidate_thin_N1024"),
            ("candidate_full_N1024", "old_full_N1024"),
        ])
    for left, right in pair_names:
        aa, bb = cases[left], cases[right]
        x, rho, vel = aa["x"], aa["rho"], aa["vel"]
        near = (x > a.window[0]) & (x < a.window[1])
        fit = minimize_scalar(lambda shift: np.mean((rho[near]-np.interp(
            x[near]-shift, bb["x"], bb["rho"]))**2),
            bounds=(-.005,.005), method="bounded", options={"xatol":1e-8})
        base_vel = np.interp(x, bb["x"], bb["vel"])
        shifted_vel = np.interp(x-fit.x, bb["x"], bb["vel"])
        pairs[left+"_minus_"+right] = {
            "time_difference_code": aa["time"]-bb["time"],
            "density_phase_shift_code": float(fit.x),
            "local_velocity_L1_raw": float(np.mean(np.abs(vel[near]-base_vel[near]))),
            "local_velocity_L1_after_density_phase_fit": float(np.mean(
                np.abs(vel[near]-shifted_vel[near]))),
            "local_density_L1_raw": float(np.mean(np.abs(rho[near]-np.interp(
                x[near], bb["x"], bb["rho"])))),
        }
    result = {"index":a.index,"window":a.window,"cases":rows,"pairwise":pairs}
    if a.candidate_full:
        x=cases["candidate_full_N1024"]["x"]
        near=(x>a.window[0])&(x<a.window[1])
        def sampled(name):
            d=cases[name]
            return np.interp(x,d["x"],d["vel"])
        old_full_v=sampled("old_full_N1024")
        old_thin_v=sampled("old_thin_N1024")
        frozen_full_v=sampled("candidate_full_N1024")
        frozen_thin_v=sampled("candidate_thin_N1024")
        source_full=old_full_v-frozen_full_v
        source_thin=old_thin_v-frozen_thin_v
        result["source_by_layout_factorial"]={
            "old_full_time_minus_frozen_full_code":cases["old_full_N1024"]["time"]-cases["candidate_full_N1024"]["time"],
            "old_thin_time_minus_frozen_thin_code":cases["old_thin_N1024"]["time"]-cases["candidate_thin_N1024"]["time"],
            "local_L1_old_minus_frozen_full":float(np.mean(abs(source_full[near]))),
            "local_L1_old_minus_frozen_thin":float(np.mean(abs(source_thin[near]))),
            "local_L1_full_minus_thin_in_frozen":float(np.mean(abs((frozen_full_v-frozen_thin_v)[near]))),
            "local_L1_full_minus_thin_in_old":float(np.mean(abs((old_full_v-old_thin_v)[near]))),
            "local_L1_source_by_layout_interaction":float(np.mean(abs((source_full-source_thin)[near]))),
        }
    a.out.mkdir(parents=True,exist_ok=True)
    stem=f"wor119_thin_full_{index}"+("_exact" if a.candidate_full else "")
    (a.out/f"{stem}.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    for key,d in cases.items():
        x,vel=d["x"],d["vel"]
        vref=np.interp(x,reference["x"],reference["vel"])
        axes[0].plot(x,vel,label=key.replace("_"," "),lw=1.3)
        axes[1].plot(x,vel-vref,label=key.replace("_"," "),lw=1.3)
    axes[0].set_ylabel("velocity (code units)")
    axes[1].set_ylabel("velocity minus Rad EoS")
    axes[1].set_xlabel("x (code units)")
    axes[1].axhline(0,color="black",lw=.7)
    axes[1].set_xlim(a.window[0]-.02,a.window[1]+.02)
    axes[0].legend(fontsize=7)
    for ax in axes:ax.grid(alpha=.25)
    fig.savefig(a.out/f"{stem}.png",dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
