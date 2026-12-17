#!/usr/bin/env python3
"""Independent Fourier-Galerkin BE reference for sinusoidal D(x) diffusion.

The coefficient coupling is derived analytically. The truncated spectral
system is converged by increasing the mode cutoff; it is not an elementary
closed-form Gaussian solution and must be described as a spectral reference.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.linalg import solve_banded


SIGMA = 0.06
BACKGROUND = 1.0
AMPLITUDE = 0.05
D = 0.06245676208333333
DT = 0.00025
STEPS = 12
EPSILON = 0.5
DEFAULT_K = 32


def reference(steps: int, grid_n: int, cutoff: int = DEFAULT_K) -> np.ndarray:
    n = np.arange(-cutoff, cutoff + 1)
    gaussian = (np.sqrt(2 * np.pi) * SIGMA
                * np.exp(-2 * np.pi**2 * SIGMA**2 * n**2)
                * np.where(n % 2, -1, 1))
    coefficient = np.empty((len(n), len(n), len(n)), dtype=float)
    transverse_n2 = n[:, None]**2 + n[None, :]**2
    transverse_initial = gaussian[:, None] * gaussian[None, :]
    alpha = DT * (2 * np.pi)**2 * D
    for transverse in np.unique(transverse_n2):
        band = np.zeros((3, len(n)), dtype=float)
        band[1] = 1.0 + alpha * (n**2 + transverse)
        adjacent = 0.5 * alpha * EPSILON * (n[:-1] * n[1:] + transverse)
        band[0, 1:] = adjacent
        band[2, :-1] = adjacent
        x_coefficient = gaussian.copy()
        for _ in range(steps):
            x_coefficient = solve_banded((1, 1), band, x_coefficient,
                                         overwrite_ab=False, check_finite=True)
        mask = transverse_n2 == transverse
        coefficient[:, mask] = (AMPLITUDE * x_coefficient[:, None]
                                * transverse_initial[mask][None, :])
    # Evaluate exact cell averages of every retained Fourier mode.
    one = np.sinc(n / grid_n) * np.exp(1j * np.pi * n / grid_n)
    coefficient = (coefficient * one[:, None, None]
                   * one[None, :, None] * one[None, None, :])
    folded = np.zeros((grid_n, grid_n, grid_n), dtype=complex)
    ii, jj, kk = np.meshgrid(n % grid_n, n % grid_n, n % grid_n, indexing="ij")
    np.add.at(folded, (ii, jj, kk), coefficient)
    folded[0, 0, 0] += BACKGROUND
    result = np.fft.ifftn(folded * grid_n**3)
    assert np.abs(result.imag).max() < 1e-12
    # The spectral construction above is indexed (x,y,z), while Athena++ HDF
    # blocks and analyse_snapshot use (z,y,x).
    return result.real.transpose(2, 1, 0)


def analyse_snapshot(path: Path, refs: dict[int, np.ndarray]) -> dict[str, float]:
    l1 = l2 = linf = energy = 0.0
    min_er = np.inf
    rho_linf = 0.0
    sigma_ratio_min, sigma_ratio_max = np.inf, -np.inf
    active_cells = 0
    with h5py.File(path) as h:
        levels = h["Levels"][:]
        for b in range(len(levels)):
            value = np.asarray(h["user_out_var"][0, b])
            rho = np.asarray(h["user_out_var"][1, b])
            sigma_r = np.asarray(h["user_out_var"][2, b])
            shape = value.shape
            faces = [np.asarray(h[f"x{i}f"][b]) for i in (3, 2, 1)]
            native_n = [round(1 / float(f[1] - f[0])) for f in faces]
            assert native_n[0] == native_n[1] == native_n[2]
            start = [round(float(f[0]) * native_n[0]) for f in faces]
            sl = tuple(slice(s, s + count) for s, count in zip(start, shape))
            expected = refs[native_n[0]][sl]
            difference = np.abs(value - expected)
            cell_volume = np.prod([float(f[1] - f[0]) for f in faces])
            l1 += difference.sum() * cell_volume
            l2 += np.square(difference).sum() * cell_volume
            linf = max(linf, float(difference.max()))
            energy += value.sum() * cell_volume
            min_er = min(min_er, float(value.min()))
            xcenters = 0.5 * (faces[2][1:] + faces[2][:-1])
            rho_exact = 1.0 / (1.0 + EPSILON * np.cos(2 * np.pi * xcenters))
            rho_linf = max(rho_linf, float(np.max(np.abs(rho - rho_exact[None, None, :]))))
            sigma_ratio = sigma_r / rho
            sigma_ratio_min = min(sigma_ratio_min, float(sigma_ratio.min()))
            sigma_ratio_max = max(sigma_ratio_max, float(sigma_ratio.max()))
            active_cells += value.size
        time = float(h.attrs["Time"])
    return dict(L1=l1, L2=np.sqrt(l2), Linf=linf, energy=energy,
                min_Er=min_er, active_cells=active_cells, time=time,
                rho_Linf=rho_linf, sigma_over_rho_min=sigma_ratio_min,
                sigma_over_rho_max=sigma_ratio_max)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="XD directory containing analytic Gaussian runs")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    resolutions = (32, 40, 64, 80, 128)
    r0 = {n: reference(0, n) for n in resolutions}
    rf = {n: reference(STEPS, n) for n in resolutions}
    # Spectral-truncation convergence is independent of Athena++ grids.
    for n in (40, 80, 128):
        assert np.max(np.abs(rf[n] - reference(STEPS, n, cutoff=40))) < 2e-12
    for values in (r0, rf):
        averaged = values[128].reshape(64, 2, 64, 2, 64, 2).mean((1, 3, 5))
        assert np.max(np.abs(averaged - values[64])) < 2e-14
    rows = []
    for case in ("u32", "u40", "u64", "u80", "u128", "s32", "s64"):
        folder = a.root / "runs" / case
        files = sorted(folder.glob("*.fields.*.athdf"))
        if len(files) != 2 or not (folder / "status.txt").is_file():
            print(f"pending: {case}")
            continue
        log = (folder / "mpi-0.log").read_text()
        if "FATAL ERROR" in log:
            print(f"failed: {case}")
            continue
        nr = re.findall(r"\[NR\] status=(\w+) iterations=(\d+)", log)
        nr = [(status, int(count)) for status, count in nr if status != "dt_zero_initialization"]
        fg = re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)", log)
        if len(nr) != STEPS or not all(status == "converged" for status, _ in nr):
            print(f"not converged: {case}, {nr}")
            continue
        initial = analyse_snapshot(files[0], r0)
        final = analyse_snapshot(files[1], rf)
        assert abs(final["time"] - STEPS * DT) < 1e-12
        final.update(case=case, initial_Linf=initial["Linf"],
                     energy_relative_drift=(final["energy"] - initial["energy"]) / initial["energy"],
                     newton_iterations=sum(count for _, count in nr),
                     fgmres_iterations=sum(int(count) for count, _ in fg),
                     max_true_linear_relative_residual=max(float(res) for _, res in fg),
                     binary_sha=(folder / "hashes.txt").read_text().splitlines()[1].split()[0])
        assert final["initial_Linf"] < 1e-12
        assert abs(final["energy_relative_drift"]) < 1e-12
        assert final["min_Er"] > 0
        assert final["max_true_linear_relative_residual"] < 1e-10
        assert final["rho_Linf"] < 1e-10
        assert final["sigma_over_rho_max"] - final["sigma_over_rho_min"] < 1e-10
        rows.append(final)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
