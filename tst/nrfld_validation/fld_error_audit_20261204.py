#!/usr/bin/env python3
"""Reanalyse archived closed-box and thermal-wave outputs without changing them.

Run with --runs /path/to/fld_error_runs_20261204 --out /path/to/results.
The HDF5 profiles are single precision; conservation is read from double HST.
"""
import argparse
import json
import math
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A_RAD = 7.5657e-15
C_LIGHT = 2.99792458e10


def history(path):
    lines = path.read_text().splitlines()
    columns = {name: int(index)-1 for index, name in
               re.findall(r"\[(\d+)\]=([^\s]+)", lines[1])}
    values = np.loadtxt(path, comments="#")
    times = values[:, columns["time"]]
    keep = np.r_[True, np.diff(times) > 0]
    values = values[keep]
    return {name: values[:, index] for name, index in columns.items()}


def closed_box(runs, out):
    cases = {
        "archived WOR-64": Path("/mnt/d/output/rad/closed_box_report_dt_sweep_20261103/tol_1e-08/output/closed_box_tol_1e-08.hst"),
        "archived old source 2 cycles": runs/"closed_box_old_2cycle",
        "frozen schedule": runs/"closed_box_frozen_28cycle",
        "old schedule A/B": runs/"closed_box_old_schedule_28cycle",
    }
    fig, (axm, axe) = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True)
    results = {}
    for label, location in cases.items():
        path = location if location.is_file() else next(location.glob("*.hst"))
        h = history(path)
        m = (h["box_mass"]-h["box_mass"][0])/h["box_mass"][0]
        e = (h["box_energy"]-h["box_energy"][0])/h["box_energy"][0]
        axm.plot(h["time"], m, label=label)
        axe.plot(h["time"], e, label=label)
        results[label] = {
            "history": str(path), "cycles": int(len(h["time"])-1),
            "final_time": float(h["time"][-1]),
            "mass_final_relative": float(m[-1]),
            "energy_final_relative": float(e[-1]),
            "mass_max_absolute_relative": float(np.max(np.abs(m))),
            "energy_max_absolute_relative": float(np.max(np.abs(e))),
        }
    for ax, label in ((axm, "mass relative change"), (axe, "total energy relative change")):
        ax.set_ylabel(label)
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
    axe.set_xlabel("time (code units)")
    fig.tight_layout()
    fig.savefig(out/"closed_box_schedule_ab.png", dpi=180)
    plt.close(fig)
    ledger_path = runs/"closed_box_old_ledger_2cycle"/"run.log"
    pattern = re.compile(r"\[CLOSED_BOX_MASS_LEDGER\] cycle=(\d+) wght=(\S+) before=(\S+) net_face_flux=(\S+) predicted_delta=(\S+) observed_delta=(\S+)")
    ledger = [{"cycle": int(m.group(1)), "weight": float(m.group(2)),
               "before": float(m.group(3)), "net_face_flux": float(m.group(4)),
               "predicted_delta": float(m.group(5)), "observed_delta": float(m.group(6))}
              for m in pattern.finditer(ledger_path.read_text())]
    results["stage_ledger"] = ledger
    return results


def thermal_field(path):
    with h5py.File(path) as f:
        names = [s.decode() for s in f.attrs["VariableNames"]]
        q = f["user_out_var"]
        t = np.asarray(q[names.index("Tgas")], dtype=float)
        er = np.asarray(q[names.index("Erad")], dtype=float)
        x = np.broadcast_to(np.asarray(f["x1v"])[:, None, None, :], t.shape)
        y = np.broadcast_to(np.asarray(f["x2v"])[:, None, :, None], t.shape)
        z = np.broadcast_to(np.asarray(f["x3v"])[:, :, None, None], t.shape)
        dx = np.diff(np.asarray(f["x1f"]), axis=1)[:, None, None, :]
        dy = np.diff(np.asarray(f["x2f"]), axis=1)[:, None, :, None]
        dz = np.diff(np.asarray(f["x3f"]), axis=1)[:, :, None, None]
        v = np.broadcast_to(dx*dy*dz, t.shape)
        return {"temperature": t.ravel(), "radiation": er.ravel(),
                "radius": np.sqrt(x*x+y*y+z*z).ravel(), "volume": v.ravel(),
                "dx": float(np.min(dx)), "time": float(f.attrs["Time"])}


def similarity(radius, time):
    m, dim, cv, chi, energy = 2.5, 3., .05, 1e-3, 3e7
    beta = 1/(dim*m+2)
    alpha = dim*beta
    diff = 4*A_RAD*C_LIGHT/(3*chi*cv)
    b = m*beta/(2*diff)
    integral = .5*math.gamma(1.5)*math.gamma(1+1/m)/math.gamma(2.5+1/m)
    a = ((energy/cv)*b**1.5/(4*math.pi*integral))**(1/(1/m+1.5))
    core = np.maximum(a-b*np.asarray(radius)**2*time**(-2*beta), 0)
    temperature = np.maximum(time**(-alpha)*core**(1/m), 1.)
    threshold_core = 10.**m*time**(m*alpha)
    continuous_front = math.sqrt(max(a-threshold_core, 0)/b)*time**beta
    return temperature, continuous_front


def shell_front(radius, volume, temperature, width, threshold=10.):
    index = np.floor(radius/width).astype(int)
    weight = np.bincount(index, weights=volume)
    center = np.bincount(index, weights=radius*volume)/np.maximum(weight, 1e-300)
    mean = np.bincount(index, weights=temperature*volume)/np.maximum(weight, 1e-300)
    use = weight > 0
    center, mean = center[use], mean[use]
    i = np.flatnonzero(mean > threshold)[-1]
    front = float(np.interp(threshold, [mean[i+1], mean[i]], [center[i+1], center[i]]))
    return front, center, mean


def thermal_wave(runs, out):
    archived = Path("/mnt/d/output/rad/thermal_wave_validation_20261103")
    cases = {"archived N32": archived/"uniform32_final"/"output",
             "archived N64": archived/"uniform64_final"/"output",
             "frozen N32": runs/"thermal32_baseline",
             "frozen N32 dt/2": runs/"thermal32_dt_half",
             "frozen N32 kappaP*10": runs/"thermal32_kappa10"}
    result = {}
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, location in cases.items():
        files = sorted(location.glob("*.full3d.*.athdf"))
        if len(files) < 2:
            continue
        state = thermal_field(files[-1])
        t, er, r, v = (state[k] for k in ("temperature", "radiation", "radius", "volume"))
        analytic, continuous_front = similarity(r, 1e-6+state["time"])
        front, rr, tt = shell_front(r, v, t, state["dx"])
        sampled_front, _, _ = shell_front(r, v, analytic, state["dx"])
        trad = np.power(np.maximum(er, 0)/A_RAD, .25)
        near = (t >= 5.) & (t < 15.)
        h = history(next(location.glob("*.hst")))
        energy = h["all_E"]
        result[label] = {"files": [str(p) for p in files], "cycles": int(len(h["time"])-1),
                         "time_s": state["time"], "front_shell_cm": front,
                         "front_sampled_analytic_cm": sampled_front,
                         "front_continuous_analytic_cm": continuous_front,
                         "front_evolution_residual_cm": front-sampled_front,
                         "front_estimator_bias_cm": sampled_front-continuous_front,
                         "temperature_l1_normalized": float(np.sum(np.abs(t-analytic)*v)/np.sum(analytic*v)),
                         "temperature_contrast_l1_normalized": float(np.sum(np.abs(t-analytic)*v)/np.sum(np.maximum(analytic-1,0)*v)),
                         "near_front_abs_Tgas_Trad_p95_K": float(np.quantile(np.abs(t[near]-trad[near]), .95)),
                         "near_front_cells": int(np.sum(near)),
                         "energy_relative_drift": float((energy[-1]-energy[0])/energy[0])}
        ax.plot(rr, tt, label=label)
    x = np.linspace(0, 120, 400)
    ax.plot(x, similarity(x, 1.1e-6)[0], "k--", label="analytic cell-center profile")
    ax.set_xlim(20, 100)
    ax.set_ylim(0, 70)
    ax.set_xlabel("radius (cm)")
    ax.set_ylabel("gas temperature (K)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out/"thermal_wave_front_controls.png", dpi=180)
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = {"closed_box": closed_box(args.runs, args.out),
            "thermal_wave": thermal_wave(args.runs, args.out)}
    (args.out/"results.json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    main()
