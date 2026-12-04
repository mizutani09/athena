#!/usr/bin/env python3
"""Compare center-sampled and conserved-cell-average thermal-wave starts."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import history, shell_front, similarity, thermal_field  # noqa: E402
from analyze_thermal_cell_average import cell_average_reference  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows, shells = {}, {}
    reference = None
    for mode in ("center", "cell_average"):
        run = a.runs/f"thermal64_initial_{mode}"
        initial_file = run/"out"/f"thermal64_initial_{mode}.full3d.00000.athdf"
        final_file = run/"out"/f"thermal64_initial_{mode}.full3d.00001.athdf"
        initial, final = thermal_field(initial_file), thermal_field(final_file)
        radius, volume, width = final["radius"], final["volume"], final["dx"]
        if reference is None:
            center = similarity(radius, 1e-6+final["time"])[0]
            avg = cell_average_reference(final_file, 7)
            reference = {"center": center, "cell_average": avg}
        t = final["temperature"]
        f, rr, shell = shell_front(radius, volume, t, width)
        _, _, initial_shell = shell_front(initial["radius"], initial["volume"],
                                        initial["temperature"], width)
        h = history(run/"out"/f"thermal64_initial_{mode}.hst")
        row = {
            "initial_HDF_sha256": sha(initial_file), "final_HDF_sha256": sha(final_file),
            "input_sha256": sha(run/"input.used"), "run_log_sha256": sha(run/"run.log"),
            "history_sha256": sha(run/"out"/f"thermal64_initial_{mode}.hst"),
            "time_s": final["time"], "front_cm": f,
            "initial_excess_energy_erg": float(h["all_E"][0]),
            "final_excess_energy_erg": float(h["all_E"][-1]),
            "energy_relative_drift": float((h["all_E"][-1]-h["all_E"][0])/h["all_E"][0]),
            "contrast_L1_to_center": float(np.sum(np.abs(t-center)*volume)/
                                            np.sum(np.maximum(center-1,0)*volume)),
            "contrast_L1_to_cell_average": float(np.sum(np.abs(t-avg)*volume)/
                                                 np.sum(np.maximum(avg-1,0)*volume)),
            "initial_profile_change_L1_to_center_case": None,
        }
        rows[mode] = row
        shells[mode] = (rr, shell, initial_shell)
        if mode == "center":
            t_center_initial, t_center_final = initial["temperature"], t
        else:
            row["initial_profile_change_L1_to_center_case"] = float(
                np.sum(np.abs(initial["temperature"]-t_center_initial)*initial["volume"])/
                np.sum(np.maximum(t_center_initial-1,0)*initial["volume"]))
            row["final_profile_change_L1_to_center_case"] = float(
                np.sum(np.abs(t-t_center_final)*volume)/
                np.sum(np.maximum(t_center_final-1,0)*volume))
    result = {"runs": rows,
              "analytic_front_center_sampled_cm": shell_front(radius, volume, center, width)[0],
              "analytic_front_cell_average_order7_cm": shell_front(radius, volume, avg, width)[0],
              "initialization_effect_on_final_front_cm": rows["cell_average"]["front_cm"]-rows["center"]["front_cm"],
              "initialization_effect_on_final_energy_erg": rows["cell_average"]["initial_excess_energy_erg"]-rows["center"]["initial_excess_energy_erg"]}
    original_file = a.runs/"thermal64_ghost_only_trial_full/uniform64_final.full3d.00001.athdf"
    original = thermal_field(original_file)
    center_file = a.runs/"thermal64_initial_center/out/thermal64_initial_center.full3d.00001.athdf"
    center_case = thermal_field(center_file)
    result["original_center_case_reproduction"] = {
        "original_HDF_sha256": sha(original_file),
        "new_center_HDF_sha256": sha(center_file),
        "temperature_max_abs_difference_K": float(np.max(np.abs(
            original["temperature"]-center_case["temperature"]))),
        "radiation_max_abs_difference_code": float(np.max(np.abs(
            original["radiation"]-center_case["radiation"]))),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"thermal_initial_ab_results.json").write_text(json.dumps(result, indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    for mode, (rr, shell, _) in shells.items():
        ax.plot(rr, shell, label=f"{mode} initialization")
    for key, style in (("center", "k--"), ("cell_average", "k:")):
        _, rr, shell = shell_front(radius, volume, reference[key], width)
        ax.plot(rr, shell, style, label=f"analytic {key}")
    ax.axhline(10, color="gray", lw=.7)
    ax.set_xlim(45, 75)
    ax.set_ylim(0, 30)
    ax.set_xlabel("radius (cm)")
    ax.set_ylabel("shell-mean gas temperature (K)")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.savefig(a.out/"thermal_initial_ab.png", dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
