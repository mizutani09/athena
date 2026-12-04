#!/usr/bin/env python3
"""Read-only energy and front comparison for the N64 thermal-wave ghost A/B."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fld_error_audit_20261204 import history, shell_front, similarity, thermal_field


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case(path, label, plot):
    hfile = next(path.glob("*.hst"))
    h = history(hfile)
    energy = h["all_E"]
    drift = (energy-energy[0])/energy[0]
    if plot is not None:
        plot.plot(h["time"], drift, label=label)
    result = {"history": str(hfile), "history_sha256": sha256(hfile),
              "cycles": int(len(h["time"])-1),
              "energy_delta_erg": float(energy[-1]-energy[0]),
              "energy_relative_drift": float(drift[-1]),
              "step2_energy_delta_erg": float(energy[2]-energy[0])}
    fields = sorted(path.glob("*.full3d.*.athdf"))
    if len(fields) >= 2:
        f = thermal_field(fields[-1])
        temp, r, v = (f[k] for k in ("temperature", "radius", "volume"))
        ref, _ = similarity(r, 1e-6+f["time"])
        front, _, _ = shell_front(r, v, temp, f["dx"])
        result.update({"field": str(fields[-1]), "field_sha256": sha256(fields[-1]),
                       "front_shell_cm": front,
                       "temperature_contrast_l1_normalized": float(
                           np.sum(np.abs(temp-ref)*v)/np.sum(np.maximum(ref-1., 0)*v))})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    cases = {
        "archived N64": Path("/mnt/d/output/rad/thermal_wave_validation_20261103/uniform64_final/output"),
        "frozen N64": args.runs/"thermal64_frozen",
        "N64 ghost-only opacity diagnostic": args.runs/"thermal64_ghost_only_trial_full",
        "N64 16^3 blocks, 2 cycles": args.runs/"thermal64_block16_2cycle_hdf",
        "N64 64^3 block, 2 cycles": args.runs/"thermal64_oneblock_2cycle",
        "N64 8^3 blocks, diffusion off, 2 cycles": args.runs/"thermal64_block8_cutdiff_2cycle",
        "N64 8^3 blocks, fixed opacity, 2 cycles": args.runs/"thermal64_block8_fixedsigma_2cycle",
        "N64 8^3 blocks, initial NR boundary trial, 2 cycles": args.runs/"thermal64_initial_boundary_trial_2cycle",
        "N64 8^3 blocks, ghost-only opacity diagnostic, 2 cycles": args.runs/"thermal64_ghost_only_trial_2cycle",
    }
    result = {label: case(path, label, ax if i < 3 else None)
              for i, (label, path) in enumerate(cases.items())}
    ax.set_xlabel("time (s)")
    ax.set_ylabel("relative gas + radiation energy change")
    ax.set_xlim(0, 1e-7)
    ax.grid(alpha=.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out/"thermal64_ghost_energy_ab.png", dpi=170)
    plt.close(fig)
    (args.out/"thermal64_ghost_results.json").write_text(
        json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
