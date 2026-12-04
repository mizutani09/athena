#!/usr/bin/env python3
"""Test Mach-5 reference cell averaging and density-derived shock phase."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnose_mach5_convergence import measure
from nrfld_validation.io import read_history
from plots.plot_radiative_shock import load_analytic_profile
from wor67_spike_audit import cell_average, projected_temperature, reference_state


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(path, analytic, reference):
    metrics, profile = measure(path, analytic, 60., (-3000., 1000.))
    x = profile["x_from_shock_cm"]
    dx = profile["cell_width_cm"]
    near = np.abs(x) < 20.
    fit = np.abs(x) < 8.
    temp = profile["tgas"]
    rho = profile["rho"]
    peak = np.flatnonzero(near)[np.argmax(temp[near])]
    shock_dx = metrics["shock_dx_cm"]
    shifts = np.linspace(-shock_dx/2, shock_dx/2, 81)
    density_scores = []
    for shift in shifts:
        rho_ref = np.array([
            cell_average(reference["x"], reference["rho"],
                         center+shift-width/2, center+shift+width/2)
            for center, width in zip(x[fit], dx[fit])])
        density_scores.append(float(np.sum(
            ((rho_ref-rho[fit])/np.mean(rho[fit]))**2 * dx[fit])))
    index = int(np.argmin(density_scores))
    phase = float(shifts[index])
    fv_at_peak = float(projected_temperature(
        reference, np.array([x[peak]]), np.array([dx[peak]]))[0])
    fv_at_fitted = float(projected_temperature(
        reference, np.array([x[peak]+phase]), np.array([dx[peak]]))[0])
    phase_peaks = [float(np.max(projected_temperature(
        reference, x[near]+shift, dx[near]))) for shift in shifts]
    return {
        "file": str(path), "sha256": sha(path), "time_s": metrics["time_s"],
        "shock_cell_width_cm": shock_dx,
        "numerical_peak_K": float(temp[peak]),
        "numerical_peak_x_from_registered_shock_cm": float(x[peak]),
        "reference_FV_at_same_peak_cell_K": fv_at_peak,
        "reference_FV_at_density_fitted_phase_K": fv_at_fitted,
        "reference_FV_phase_range_peak_K": [min(phase_peaks), max(phase_peaks)],
        "density_fitted_phase_cm": phase,
        "density_fit_score_ratio_to_zero_phase": float(
            density_scores[index]/density_scores[len(shifts)//2]),
        "residual_after_density_phase_fit_K": fv_at_fitted-float(temp[peak])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    analytic = load_analytic_profile(args.reference)
    reference = reference_state(args.reference)
    files = sorted((args.case/"output").glob("*uov_x*.athdf"))[-6:]
    rows = [evaluate(path, analytic, reference) for path in files]
    h = read_history(args.case/"output")
    stats = {}
    for start in (.03, .038):
        mask = (h["time"] >= start) & (h["time"] <= .04)
        values = h["Tgas_max"][mask]
        stats[str(start)] = {"n": int(mask.sum()),
                             "min_K": float(values.min()),
                             "max_K": float(values.max()),
                             "std_K": float(values.std())}
    result = {"reference_file": str(args.reference),
              "reference_sha256": sha(args.reference),
              "history_peak_windows": stats,
              "last_six_snapshots": rows}
    (args.out/"mach5_saved_phase_results.json").write_text(
        json.dumps(result, indent=2)+"\n")
    t = np.array([r["time_s"] for r in rows])
    num = np.array([r["numerical_peak_K"] for r in rows])
    zero = np.array([r["reference_FV_at_same_peak_cell_K"] for r in rows])
    fitted = np.array([r["reference_FV_at_density_fitted_phase_K"] for r in rows])
    lo = np.array([r["reference_FV_phase_range_peak_K"][0] for r in rows])
    hi = np.array([r["reference_FV_phase_range_peak_K"][1] for r in rows])
    fig, (ax, ap) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax.fill_between(t, lo, hi, alpha=.16, label="reference FV ± half-cell phase")
    ax.plot(t, num, "o-", label="numerical peak")
    ax.plot(t, zero, "--", label="reference FV at density jump")
    ax.plot(t, fitted, "s-", label="reference FV, density-fitted phase")
    ax.set_ylabel("gas temperature peak (K)")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    ap.plot(t, [r["density_fitted_phase_cm"] for r in rows], "o-")
    ap.set_xlabel("time (s)")
    ap.set_ylabel("density-fitted phase (cm)")
    ap.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(args.out/"mach5_saved_phase.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
