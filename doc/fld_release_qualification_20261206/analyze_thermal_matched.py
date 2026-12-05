#!/usr/bin/env python3
"""Cell-average similarity comparison for the final-source thermal-wave pair."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tst/nrfld_validation"))
from run_suite import effective_settings  # noqa: E402
from thermal_wave_validation import analytic_temperature, load, similarity  # noqa: E402


def cell_average_reference(path: Path, order: int, constants: dict) -> np.ndarray:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    with h5py.File(path) as h:
        time = float(h.attrs["Time"]) + constants["init_time_s"]
        averages = []
        for b in range(h["x1v"].shape[0]):
            x = np.asarray(h["x1v"][b])[None, None, :]
            y = np.asarray(h["x2v"][b])[None, :, None]
            z = np.asarray(h["x3v"][b])[:, None, None]
            hx = np.diff(h["x1f"][b])[None, None, :] / 2
            hy = np.diff(h["x2f"][b])[None, :, None] / 2
            hz = np.diff(h["x3f"][b])[:, None, None] / 2
            avg = np.zeros(np.broadcast_shapes(x.shape, y.shape, z.shape))
            for nz, wz in zip(nodes, weights):
                zz = (z + hz*nz)**2
                for ny, wy in zip(nodes, weights):
                    yy = (y + hy*ny)**2
                    for nx, wx in zip(nodes, weights):
                        rr = np.sqrt((x + hx*nx)**2 + yy + zz)
                        avg += (wx*wy*wz/8)*analytic_temperature(rr, time, constants)
            averages.append(avg.ravel())
    return np.concatenate(averages)


def shell_profile(state: dict, temperature: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    index = np.floor(state["radius"]/state["dx_min"]).astype(int)
    volume = state["volume"]
    weight = np.bincount(index, weights=volume)
    radius = np.bincount(index, weights=state["radius"]*volume)
    mean = np.bincount(index, weights=temperature*volume)
    use = weight > 0
    return radius[use]/weight[use], mean[use]/weight[use]


def threshold_front(radius: np.ndarray, temperature: np.ndarray, threshold: float = 10.) -> float:
    above = np.flatnonzero(temperature > threshold)
    if len(above) == 0 or above[-1]+1 >= len(radius):
        raise ValueError("10 K front is outside the radial profile")
    i = above[-1]
    return float(np.interp(threshold, [temperature[i+1], temperature[i]],
                           [radius[i+1], radius[i]]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"quadrature_order": 7, "cases": {}}
    plot_rows = {}
    for name in ("uniform64_final", "amr32_final"):
        directory = args.run_root / name
        settings = effective_settings(directory / "input.used", [])
        if settings.get("problem/analytic_init_cell_average") != "true":
            raise ValueError(f"cell-average initializer is not enabled for {name}")
        constants = similarity(settings)
        field_directory = directory / "output" if (directory / "output").is_dir() else directory
        files = sorted(field_directory.glob("*.full3d.*.athdf"))
        if len(files) != 2:
            raise ValueError(f"expected initial and final full3d fields: {name}")
        records = {}
        for label, path in zip(("initial", "final"), files):
            state = load(path)
            reference = cell_average_reference(path, 7, constants)
            radius, numerical = shell_profile(state, state["Tgas"])
            ref_radius, analytic = shell_profile(state, reference)
            if not np.allclose(radius, ref_radius):
                raise ValueError("numerical and reference radial shells differ")
            denominator = np.sum(np.maximum(reference-constants["ambient"], 0)
                                 *state["volume"])
            records[label] = {
                "elapsed_time_s": state["time_s"],
                "numerical_shell_front_10K_cm": threshold_front(radius, numerical),
                "cell_average_reference_shell_front_10K_cm": threshold_front(radius, analytic),
                "Tgas_contrast_L1": float(np.sum(np.abs(state["Tgas"]-reference)
                                                  *state["volume"])/denominator),
            }
            if label == "final":
                plot_rows[name] = (radius, numerical, analytic)
                with (args.output / f"{name}_radial.csv").open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(("radius_cm", "Tgas_K", "analytic_cell_average_K"))
                    writer.writerows(zip(radius, numerical, analytic))
        result["cases"][name] = records
    r, t, ref = plot_rows["uniform64_final"]
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.plot(r, t, label="Uniform 64")
    r_amr, t_amr, _ = plot_rows["amr32_final"]
    ax.plot(r_amr, t_amr, label="AMR 32 + refinement", linestyle="--")
    ax.plot(r, ref, color="black", label="cell-average similarity reference")
    ax.set(xlim=(20, 100), ylim=(0, 70), xlabel="radius (cm)", ylabel="shell-mean Tgas (K)")
    ax.legend()
    fig.savefig(args.output / "thermal_matched.png", dpi=180)
    fig.savefig(args.output / "thermal_matched.pdf", metadata={"CreationDate": None})
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
