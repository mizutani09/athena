#!/usr/bin/env python3
"""Reduce fixed-source WOR-215 Courant runs without claiming flux diagnostics."""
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
from streaming_front_convergence import C, FINAL_TIME, RIGHT, profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", action="append", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    curves = []
    binaries = set()
    sources = set()
    for root in args.root:
        summary = json.loads((root / "summary.json").read_text())
        binaries.add(summary["binary_sha256"])
        sources.add(summary["source_sha256"])
        for name, result in summary["cases"].items():
            if result["status"] != "passed":
                raise ValueError(f"Invalid run {root}/{name}")
            directory = root / "cases" / name
            x, fields, end_time, cycles = profile(directory / result["profile"])
            if abs(end_time - FINAL_TIME) > 1e-15 or cycles != result["cycles"]:
                raise ValueError(f"Inconsistent final state {name}")
            dx = result["dx_cm"]
            dt = result["dt_s"]
            last_dt = end_time - (cycles-1)*dt
            if not 0 < last_dt <= dt*(1+1e-6):
                raise ValueError(f"Invalid final fractional step {name}: {last_dt}")
            front = result["front0_cm"] + C*end_time
            ahead = x > front
            excess = np.maximum(fields["Erad"]-RIGHT, 0.0)
            row = {
                "case": name, "C_rad": C*dt/dx, "dx_cm": dx,
                "nominal_dt_s": dt, "cycles": cycles,
                "last_dt_s_inferred": last_dt,
                "last_dt_over_nominal": last_dt/dt,
                "x90_cm": result["x90_cm"],
                "x50_cm": result["x50_cm"],
                "x10_cm": result["x10_cm"],
                "width_10_90_cm": result["width_10_90_cm"],
                "x50_minus_x0_ct_cm": result["x50_error_cm"],
                "ahead_excess_energy_erg_cm2": float(np.sum(excess[ahead])*dx),
                "ahead_background_energy_erg_cm2": float(np.sum(ahead)*RIGHT*dx),
                "initial_excess_ahead_energy_erg_cm2": 0.0,
                "integrated_radiation_energy_erg_cm2": result["integrated_E_cm"],
                "max_newton_residual": result["max_newton_residual"],
                "max_true_linear_to_target": result["max_fgmres_ratio"],
                "solver_ok": result["solver_ok"],
            }
            rows.append(row)
            curves.append((row["C_rad"], x, fields["Erad"]))
    if len(binaries) != 1 or len(sources) != 1:
        raise ValueError("Runs use different binaries or sources")
    rows.sort(key=lambda row: row["C_rad"])
    with (args.output_dir / "streaming_courant.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "source_binary.json").write_text(json.dumps({
        "binary_sha256": next(iter(binaries)),
        "source_inventory_sha256": next(iter(sources)),
        "roots": [str(x) for x in args.root],
    }, indent=2) + "\n")
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 6.2), sharex=True)
    for cour, x, er in sorted(curves):
        label = f"$C_{{\\rm rad}}={cour:g}$"
        axes[0].plot(x, er, lw=1.6, label=label)
        axes[1].semilogy(x, np.maximum(er-RIGHT, 1e-12), lw=1.6)
    front = 10+C*FINAL_TIME
    for ax in axes:
        ax.axvline(front, color="0.25", ls="--", lw=1)
        ax.set_xlim(5, 95)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel(r"$E_r$ [erg cm$^{-3}$]")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set_ylabel(r"$E_r-E_{\rm bg}$ [erg cm$^{-3}$]")
    axes[1].set_xlabel("x [cm]")
    axes[1].set_ylim(1e-10, 2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "streaming_courant_profiles.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
