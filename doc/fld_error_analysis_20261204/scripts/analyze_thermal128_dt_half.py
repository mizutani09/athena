#!/usr/bin/env python3
"""Measure N128 thermal-wave time-step effect with identical initial fields."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tst/nrfld_validation"))
from fld_error_audit_20261204 import A_RAD, history, shell_front, similarity, thermal_field  # noqa: E402
from analyze_thermal_cell_average import cell_average_front_shell, cell_average_reference  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for mode in ("baseline", "half"):
        for kind in ("initial", "final", "history"):
            p.add_argument(f"--{mode}-{kind}", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    fields = {}
    rows = {}
    shells = {}
    for mode in ("baseline", "half"):
        ip = getattr(a, f"{mode}_initial")
        fp = getattr(a, f"{mode}_final")
        hp = getattr(a, f"{mode}_history")
        ini, fin, hst = thermal_field(ip), thermal_field(fp), history(hp)
        front, rr, shell = shell_front(fin["radius"], fin["volume"], fin["temperature"], fin["dx"])
        near = (fin["temperature"] >= 5) & (fin["temperature"] < 15)
        trad = np.maximum(fin["radiation"] / A_RAD, 0)**.25
        fields[mode] = (ini, fin)
        shells[mode] = (rr, shell)
        rows[mode] = {
            "initial_HDF_sha256": sha(ip), "final_HDF_sha256": sha(fp),
            "history_sha256": sha(hp), "time_s": fin["time"], "cycles": len(hst["all_E"]) - 1,
            "front_cm": float(front),
            "near_front_abs_Tgas_minus_Trad_p95_K": float(np.quantile(abs(fin["temperature"][near] - trad[near]), .95)),
            "initial_excess_energy_erg": float(hst["all_E"][0]),
            "energy_relative_drift": float(hst["all_E"][-1] / hst["all_E"][0] - 1),
        }
    base_i, base_f = fields["baseline"]
    half_i, half_f = fields["half"]
    assert abs(base_f["time"] - half_f["time"]) < 1e-12
    assert np.array_equal(base_f["radius"], half_f["radius"])
    assert np.array_equal(base_i["temperature"], half_i["temperature"])
    assert np.array_equal(base_i["radiation"], half_i["radiation"])
    radius, volume, width = base_f["radius"], base_f["volume"], base_f["dx"]
    ref_center = similarity(radius, 1e-6 + base_f["time"])[0]
    ref_avg = cell_average_reference(a.baseline_final, 5)
    ref_front_shell = cell_average_front_shell(a.baseline_final, 5)
    front_center = shell_front(radius, volume, ref_center, width)[0]
    front_avg = shell_front(radius, volume, ref_front_shell, width)[0]
    den_center = np.sum(np.maximum(ref_center - 1, 0) * volume)
    den_avg = np.sum(np.maximum(ref_avg - 1, 0) * volume)
    for mode, (_, field) in fields.items():
        temp = field["temperature"]
        rows[mode]["contrast_L1_to_center"] = float(np.sum(abs(temp - ref_center) * volume) / den_center)
        rows[mode]["contrast_L1_to_cell_average_order5"] = float(np.sum(abs(temp - ref_avg) * volume) / den_avg)
        rows[mode]["front_residual_to_center_cm"] = float(rows[mode]["front_cm"] - front_center)
        rows[mode]["front_residual_to_cell_average_order5_cm"] = float(rows[mode]["front_cm"] - front_avg)
    result = {
        "identical_initial_Tgas_and_Erad_HDF_values": True,
        "runs": rows,
        "dt_half_front_shift_cm": rows["half"]["front_cm"] - rows["baseline"]["front_cm"],
        "dt_half_final_profile_L1_to_baseline": float(np.sum(abs(half_f["temperature"] - base_f["temperature"]) * volume) / np.sum(np.maximum(base_f["temperature"] - 1, 0) * volume)),
        "reference_center_front_cm": float(front_center),
        "reference_cell_average_order5_front_shell_cm": float(front_avg),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "thermal128_dt_half_results.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), constrained_layout=True)
    for mode, (r, shell) in shells.items():
        axes[0].plot(r, shell, label=mode)
        axes[1].plot(r, shell, label=mode)
    rref, sref = shell_front(radius, volume, ref_front_shell, width)[1:]
    axes[1].plot(rref, sref, "k:", label="analytic cell means")
    for ax in axes:
        ax.axhline(10, color="gray", lw=.7)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set(xlim=(47, 70), ylim=(0, 30), ylabel="shell-mean gas temperature (K)")
    axes[1].set(xlim=(56.5, 59), ylim=(0, 30), xlabel="radius (cm)", ylabel="10 K front zoom (K)")
    fig.savefig(a.out / "thermal128_dt_half.png", dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
