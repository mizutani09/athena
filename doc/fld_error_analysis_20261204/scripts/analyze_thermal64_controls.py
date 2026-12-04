#!/usr/bin/env python3
"""Read-only N64 thermal-wave dt and Planck-opacity controls with ghost fix."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import (A_RAD, history, shell_front,
                                      similarity, thermal_field)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(path):
    field = sorted(path.glob("*.full3d.*.athdf"))[-1]
    hst = next(path.glob("*.hst"))
    state = thermal_field(field)
    t, er, r, v = (state[k] for k in ("temperature", "radiation", "radius", "volume"))
    ref, continuum = similarity(r, 1e-6+state["time"])
    front, rr, shell_t = shell_front(r, v, t, state["dx"])
    sampled, _, _ = shell_front(r, v, ref, state["dx"])
    trad = np.maximum(er/A_RAD, 0)**.25
    near = (t >= 5) & (t < 15)
    e = history(hst)["all_E"]
    stats = {
        "field": str(field), "field_sha256": sha(field),
        "history": str(hst), "history_sha256": sha(hst),
        "cycles": len(e)-1, "time_s": state["time"],
        "front_cm": front, "sampled_analytic_front_cm": sampled,
        "continuum_analytic_front_cm": continuum,
        "evolution_residual_cm": front-sampled,
        "contrast_L1": float(np.sum(np.abs(t-ref)*v)/np.sum(np.maximum(ref-1, 0)*v)),
        "near_front_abs_Tgas_Trad_p95_K": float(np.quantile(np.abs(t[near]-trad[near]), .95)),
        "energy_relative_drift": float((e[-1]-e[0])/e[0]),
    }
    return stats, rr, shell_t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    names = {"baseline": "thermal64_ghost_only_trial_full",
             "dt_half": "thermal64_fixed_dt_half",
             "kappaP_times_10": "thermal64_fixed_kappa10",
             "kappaP_times_100": "thermal64_fixed_kappa100"}
    data = {}; shells = {}
    for key, name in names.items():
        data[key], rr, tt = evaluate(args.runs/name)
        shells[key] = (rr, tt)
    base = data["baseline"]
    for key in ("dt_half", "kappaP_times_10", "kappaP_times_100"):
        data[key]["front_change_from_baseline_cm"] = data[key]["front_cm"]-base["front_cm"]
        data[key]["contrast_L1_change_from_baseline"] = data[key]["contrast_L1"]-base["contrast_L1"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"thermal64_dt_kappa_results.json").write_text(json.dumps(data, indent=2)+"\n")
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    for key, (rr, tt) in shells.items():
        axes[0].plot(rr, tt, label=key)
        if key != "baseline":
            axes[1].plot(rr, tt-shells["baseline"][1], label=key)
    axes[0].set_ylabel("Shell mean $T_g$ (K)"); axes[0].legend()
    axes[1].set_ylabel("Difference from baseline (K)")
    axes[1].set_xlabel("radius (cm)"); axes[1].legend()
    axes[1].set_xlim(35, 80)
    fig.savefig(args.out/"thermal64_dt_kappa.png", dpi=180)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
