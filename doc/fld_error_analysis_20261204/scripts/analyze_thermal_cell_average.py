#!/usr/bin/env python3
"""Measure thermal-wave reference projection by integrating the analytic T per cell."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tst/nrfld_validation"))
from fld_error_audit_20261204 import shell_front, similarity, thermal_field  # noqa: E402


def cell_average_reference(path, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    with h5py.File(path) as h:
        t = float(h.attrs["Time"]) + 1e-6
        block_count = h["x1v"].shape[0]
        averages = []
        for b in range(block_count):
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
                        avg += (wx*wy*wz/8)*similarity(rr, t)[0]
            averages.append(avg.ravel())
        return np.concatenate(averages)


def cell_average_front_shell(path, order, rmin=50., rmax=65.):
    """Higher-order quadrature only where the finest-grid 10 K contour lies."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    with h5py.File(path) as h:
        t = float(h.attrs["Time"]) + 1e-6
        averages = []
        for b in range(h["x1v"].shape[0]):
            x = np.asarray(h["x1v"][b])[None, None, :]
            y = np.asarray(h["x2v"][b])[None, :, None]
            z = np.asarray(h["x3v"][b])[:, None, None]
            shape = np.broadcast_shapes(x.shape, y.shape, z.shape)
            radius = np.sqrt(x*x+y*y+z*z)
            mask = (radius >= rmin) & (radius <= rmax)
            xx = np.broadcast_to(x, shape)[mask]
            yy = np.broadcast_to(y, shape)[mask]
            zz = np.broadcast_to(z, shape)[mask]
            hx = np.broadcast_to(np.diff(h["x1f"][b])[None, None, :]/2, shape)[mask]
            hy = np.broadcast_to(np.diff(h["x2f"][b])[None, :, None]/2, shape)[mask]
            hz = np.broadcast_to(np.diff(h["x3f"][b])[:, None, None]/2, shape)[mask]
            avg = similarity(radius, t)[0]
            if len(xx):
                vals = np.zeros(len(xx))
                for nz, wz in zip(nodes, weights):
                    for ny, wy in zip(nodes, weights):
                        for nx, wx in zip(nodes, weights):
                            rr = np.sqrt((xx+hx*nx)**2+(yy+hy*ny)**2+(zz+hz*nz)**2)
                            vals += (wx*wy*wz/8)*similarity(rr, t)[0]
                avg[mask] = vals
            averages.append(avg.ravel())
        return np.concatenate(averages)


def evaluate(path, n):
    files = sorted(path.glob("*.full3d.*.athdf"))
    file = files[-1]
    d = thermal_field(file)
    temp, radius, volume = (d[k] for k in ("temperature", "radius", "volume"))
    center = similarity(radius, 1e-6 + d["time"])[0]
    avg2 = cell_average_reference(file, 2)
    numerical_front = shell_front(radius, volume, temp, d["dx"])[0]
    center_front = shell_front(radius, volume, center, d["dx"])[0]
    avg2_front = shell_front(radius, volume, avg2, d["dx"])[0]
    den_center = np.sum(np.maximum(center-1, 0)*volume)
    den_avg2 = np.sum(np.maximum(avg2-1, 0)*volume)
    row = {
        "n": n, "field": str(file),
        "field_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "numerical_front_cm": numerical_front,
        "center_sampled_reference_front_cm": center_front,
        "cell_average_order2_reference_front_cm": avg2_front,
        "reference_projection_front_shift_cm": avg2_front-center_front,
        "front_residual_to_center_sampled_cm": numerical_front-center_front,
        "front_residual_to_cell_average_cm": numerical_front-avg2_front,
        "contrast_L1_to_center_sampled": float(np.sum(np.abs(temp-center)*volume)/den_center),
        "contrast_L1_to_cell_average_order2": float(np.sum(np.abs(temp-avg2)*volume)/den_avg2),
        "reference_center_to_average_contrast_L1": float(np.sum(np.abs(center-avg2)*volume)/den_avg2),
    }
    previous, previous_front = avg2, avg2_front
    for order in ((3, 5, 7) if n <= 64 else ((3, 5) if n <= 128 else (3,))):
        average = cell_average_reference(file, order)
        front = shell_front(radius, volume, average, d["dx"])[0]
        row[f"cell_average_order{order}_reference_front_cm"] = front
        row[f"quadrature_front_order{order}_minus_previous_cm"] = front-previous_front
        row[f"quadrature_contrast_L1_order{order}_minus_previous"] = float(
            np.sum(np.abs(average-previous)*volume)/np.sum(np.maximum(average-1, 0)*volume))
        row[f"contrast_L1_to_cell_average_order{order}"] = float(
            np.sum(np.abs(temp-average)*volume)/np.sum(np.maximum(average-1, 0)*volume))
        previous, previous_front = average, front
    if n == 256:
        for order in (5, 7):
            average = cell_average_front_shell(file, order)
            front = shell_front(radius, volume, average, d["dx"])[0]
            row[f"cell_average_order{order}_front_shell_reference_cm"] = front
            row[f"front_residual_to_order{order}_front_shell_cm"] = numerical_front-front
            row[f"quadrature_front_order{order}_minus_previous_cm"] = front-previous_front
            previous_front = front
    if len(files) > 1:
        initial_file = files[0]
        initial = thermal_field(initial_file)
        initial_center = similarity(initial["radius"], 1e-6+initial["time"])[0]
        initial_average = cell_average_reference(initial_file, 2)
        initial_volume = initial["volume"]
        initial_den = np.sum(np.maximum(initial_average-1, 0)*initial_volume)
        row["initial_projection"] = {
            "field": str(initial_file),
            "field_sha256": hashlib.sha256(initial_file.read_bytes()).hexdigest(),
            "numerical_vs_center_sampled_contrast_L1": float(
                np.sum(np.abs(initial["temperature"]-initial_center)*initial_volume)/initial_den),
            "numerical_vs_cell_average_order2_contrast_L1": float(
                np.sum(np.abs(initial["temperature"]-initial_average)*initial_volume)/initial_den),
            "center_sampled_front_cm": shell_front(initial["radius"], initial_volume,
                                                   initial_center, initial["dx"])[0],
            "cell_average_order2_front_cm": shell_front(initial["radius"], initial_volume,
                                                        initial_average, initial["dx"])[0],
        }
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    paths = {32: a.runs/"thermal32_baseline",
             64: a.runs/"thermal64_ghost_only_trial_full",
             128: a.runs/"thermal128_fixed_355933",
             256: a.runs/"thermal256_fixed_355945"}
    rows = {str(n): evaluate(path, n) for n, path in paths.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"thermal_cell_average_results.json").write_text(json.dumps(rows, indent=2)+"\n")
    ns = np.array(sorted(paths))
    fig, ax = plt.subplots(figsize=(6.5, 4.3), constrained_layout=True)
    ax.plot(400/ns, [rows[str(n)]["front_residual_to_center_sampled_cm"] for n in ns],
            "o-", label="center-sampled reference")
    best = {
        32: "cell_average_order7_reference_front_cm",
        64: "cell_average_order7_reference_front_cm",
        128: "cell_average_order5_reference_front_cm",
        256: "cell_average_order7_front_shell_reference_cm",
    }
    ax.plot(400/ns, [rows[str(n)]["numerical_front_cm"]-rows[str(n)][best[n]] for n in ns],
            "s--", label="cell-averaged reference, higher-order quadrature")
    ax.axhline(0, color="black", lw=.8)
    ax.set_xlabel("Cell width (cm)")
    ax.set_ylabel("Numerical 10 K shell-front residual (cm)")
    ax.grid(alpha=.3)
    ax.legend()
    fig.savefig(a.out/"thermal_cell_average_front.png", dpi=180)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
