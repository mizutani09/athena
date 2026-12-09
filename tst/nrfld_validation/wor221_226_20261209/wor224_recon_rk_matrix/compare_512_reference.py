#!/usr/bin/env python3
"""Compare static 128-cell pulse profiles to a coarsened adopted 512^3 run.

The 512^3 PPM calculation is a *numerical comparator*, not an exact solution.
Gas density, momentum and total energy are averaged conservatively in x;
primitive velocity and temperature are then reconstructed from those averages.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ORDERS = ("3", "3f", "3c", "wenoz")
RKS = ("rk2", "rk3")
GAMMA = 5.0 / 3.0
BACKGROUNDS = {"rho": 1.2, "Tgas": 1.0e7,
               "Erad": 7.5657e-15 * 1.0e28, "vel1": 0.0}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference_512_csv", type=Path)
    parser.add_argument("matrix_results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    high = read(args.reference_512_csv)
    if len(high) != 512 or not np.allclose(np.diff(high["x_cm"]), 2.0):
        raise ValueError("expected 512 uniform fine cells with dx=2 cm")
    avg = lambda a: np.asarray(a).reshape(128, 4).mean(axis=1)
    rho_f = high["static_rho"]
    vel_f = high["static_vel1"]
    pgas_f = high["static_Pgas"]
    temp_f = high["static_Tgas"]
    t_factor = temp_f * rho_f / pgas_f
    if np.ptp(t_factor) / np.mean(t_factor) > 1e-10:
        raise ValueError("reference is not a single ideal-gas EoS")
    rho = avg(rho_f)
    momentum = avg(rho_f * vel_f)
    velocity = momentum / rho
    gas_total = avg(pgas_f / (GAMMA - 1.0) + 0.5*rho_f*vel_f**2)
    pgas = (GAMMA - 1.0)*(gas_total - 0.5*rho*velocity**2)
    reference = {
        "x_cm": avg(high["x_cm"]), "rho": rho, "vel1": velocity,
        "Tgas": np.mean(t_factor)*pgas/rho,
        "Erad": avg(high["static_Erad"]),
    }
    ref_path = args.output / "coarsened_512ppm_static_reference.csv"
    fields = list(reference)
    with ref_path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(zip(*(reference[k] for k in fields)))

    rows = []
    for order in ORDERS:
        for rk in RKS:
            profile_path = args.matrix_results / f"profile_{order}_{rk}.csv"
            profile = read(profile_path)
            if not np.array_equal(profile["x"], reference["x_cm"]):
                raise ValueError(f"coarse cells do not align: {profile_path}")
            row = {"xorder": order, "integrator": rk}
            for field in BACKGROUNDS:
                denom = np.sum(abs(reference[field]-BACKGROUNDS[field]))
                row[f"{field}_relative_l1_to_512ppm"] = float(
                    np.sum(abs(profile[f"{field}_static"]-reference[field]))
                    / denom)
            difference = profile["Tgas_difference"]
            even = 0.5*(difference + difference[::-1])
            row["Tgas_frame_difference_even_l2_fraction"] = float(
                np.linalg.norm(even) / np.linalg.norm(difference))
            row["Tgas_moving_minus_static_peak_K"] = float(
                np.max(profile["Tgas_moving_aligned"]-BACKGROUNDS["Tgas"])
                - np.max(profile["Tgas_static"]-BACKGROUNDS["Tgas"]))
            rows.append(row)
    out = args.output / "comparison_to_512ppm.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "reference_sha256": sha(args.reference_512_csv),
        "matrix_metrics_sha256": sha(args.matrix_results /
                                      "wor224_recon_rk_matrix_metrics.csv"),
        "script_sha256": sha(Path(__file__)),
        "coarsened_reference_sha256": sha(ref_path),
        "comparison_sha256": sha(out),
        "method": "group four fine x cells; average density, momentum, gas total energy and radiation energy; recover velocity and ideal-gas temperature",
        "limitation": "512^3 PPM run is a numerical comparator, not an exact solution; this test does not establish formal convergence order",
    }
    (args.output / "reference_comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    for row in rows:
        print(row["xorder"], row["integrator"],
              row["Tgas_relative_l1_to_512ppm"],
              row["Tgas_frame_difference_even_l2_fraction"])


if __name__ == "__main__":
    main()
