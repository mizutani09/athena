#!/usr/bin/env python3
"""Plot source-matched WOR-218 final profiles and late peak histories."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnose_mach5_convergence import measure  # noqa: E402
from plots.plot_radiative_shock import load_analytic_profile, jump_center  # noqa: E402
from wor218_phase_audit_reused import history_for_restart  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n4096", type=Path, required=True)
    p.add_argument("--n8192", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    reference = load_analytic_profile(a.reference)
    center = jump_center(reference["x"], reference["rho"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.linewidth": 1.2, "font.size": 16})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    selected = np.abs(reference["x"]-center) < 20
    axes[0].plot(reference["x"][selected]-center,
                 reference["tgas"][selected], color="0.3", lw=2,
                 label="Steady point reference")
    rows = []
    for label, directory, color in (("N4096", a.n4096, "tab:blue"),
                                    ("N8192", a.n8192, "tab:orange")):
        files = sorted((directory/"output").glob("*uov_x*.athdf"))
        if len(files) < 6:
            raise ValueError(f"missing saved profiles: {directory}")
        metric, profile = measure(files[-1], reference, 60., (-3000., 1000.))
        if abs(metric["time_s"]-.04) > 1e-7:
            raise ValueError(f"wrong final physical time: {directory}")
        x = profile["x_from_shock_cm"]
        sel = np.abs(x) <= 20
        axes[0].plot(x[sel], profile["tgas"][sel], "-o", color=color,
                     lw=2, ms=3, label=f"{label}, t=0.04 s")
        history = history_for_restart(directory/"output")
        hsel = (history["time"] >= .03) & (history["time"] <= .04)
        axes[1].plot(history["time"][hsel], history["Tgas_max"][hsel],
                     color=color, lw=2, label=label)
        phase = json.loads((a.out/label.lower()/"mach5_saved_phase_results.json").read_text())
        final = phase["last_six_snapshots"][-1]
        rows.append(dict(case=label, job_id=359726 if label=="N4096" else 359738,
                         physical_time_s=metric["time_s"],
                         finest_dx_cm=metric["shock_dx_cm"],
                         numerical_peak_K=final["numerical_peak_K"],
                         reference_FV_at_fitted_phase_K=final[
                             "reference_FV_at_density_fitted_phase_K"],
                         peak_gap_K=final["residual_after_density_phase_fit_K"],
                         local_Tgas_L1_over_FV_spike_excess=final[
                             "local_Tgas_L1_over_FV_spike_excess"],
                         numerical_FWHM_cm=final[
                             "numerical_FWHM_at_reference_half_height_cm"],
                         FV_reference_FWHM_cm=final[
                             "FV_reference_FWHM_at_reference_half_height_cm"],
                         numerical_spike_integral_K_cm=final[
                             "local_numerical_spike_excess_K_cm"],
                         FV_reference_spike_integral_K_cm=final[
                             "local_FV_reference_spike_excess_K_cm"],
                         late_peak_min_K=phase["history_peak_windows"]["0.038"]["min_K"],
                         late_peak_max_K=phase["history_peak_windows"]["0.038"]["max_K"],
                         final_HDF_sha256=final["sha256"]))
    axes[0].set(xlabel="x − registered shock [cm]", ylabel=r"$T_{\rm gas}$ [K]",
                xlim=(-10, 20))
    axes[1].axhline(float(np.max(reference["tgas"])), color="0.45",
                    ls="--", lw=1.5, label="Steady point peak")
    axes[1].set(xlabel="Physical time [s]", ylabel=r"Maximum $T_{\rm gas}$ [K]",
                xlim=(.03, .04))
    for axis in axes:
        axis.tick_params(labelsize=16, width=1.2, length=5)
        axis.grid(alpha=.2, linewidth=.8)
        axis.legend(frameon=False, fontsize=12)
        axis.xaxis.label.set_fontsize(19)
        axis.yaxis.label.set_fontsize(19)
    fig.savefig(a.out/"wor218_n4096_n8192_interim.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(a.out/"wor218_n4096_n8192_interim.png", dpi=180)
    plt.close(fig)
    with (a.out/"wor218_full_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
