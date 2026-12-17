#!/usr/bin/env python3
"""Analytic BE Fourier reference for the periodic 3-D Gaussian diffusion test.

The Fourier coefficients are those of a periodic image sum of the Gaussian.
At sigma=0.06, omitted periodic images in the pgen's finite-box initial state
are exponentially small. The n=128 representation resolves this analytic
series to much better than the expected Athena++ spatial error.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

import h5py
import numpy as np


SIGMA = 0.06
BACKGROUND = 1.0
AMPLITUDE = 0.05
D = 0.06245676208333333
DT = 0.00025
STEPS = 12


def reference(steps: int, grid_n: int) -> np.ndarray:
    # Include Fourier harmonics beyond the Nyquist wavenumber of coarse grids.
    # Their contributions are aliased into the FFT bins after cell averaging.
    n = np.arange(-32, 33)
    # Complex coefficient of a cell average at x_j=(j+1/2)/grid_n.
    one = np.sqrt(2 * np.pi) * SIGMA * np.exp(-2 * np.pi**2 * SIGMA**2 * n**2)
    one = one * np.where(n % 2, -1, 1) * np.sinc(n / grid_n)
    one = one * np.exp(1j * np.pi * n / grid_n)
    k2 = n[:, None, None] ** 2 + n[None, :, None] ** 2 + n[None, None, :] ** 2
    coefficient = AMPLITUDE * one[:, None, None] * one[None, :, None] * one[None, None, :]
    coefficient /= (1 + D * (2 * np.pi)**2 * k2 * DT) ** steps
    folded = np.zeros((grid_n, grid_n, grid_n), dtype=complex)
    ii, jj, kk = np.meshgrid(n % grid_n, n % grid_n, n % grid_n, indexing="ij")
    np.add.at(folded, (ii, jj, kk), coefficient)
    folded[0, 0, 0] += BACKGROUND
    result = np.fft.ifftn(folded * grid_n**3)
    assert np.abs(result.imag).max() < 1e-12
    return result.real


def analyse_snapshot(path: Path, refs: dict[int, np.ndarray]) -> dict[str, float]:
    l1 = l2 = linf = energy = 0.0
    min_er = np.inf
    active_cells = 0
    with h5py.File(path) as h:
        levels = h["Levels"][:]
        for b in range(len(levels)):
            value = np.asarray(h["user_out_var"][0, b])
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
            active_cells += value.size
        time = float(h.attrs["Time"])
    return dict(L1=l1, L2=np.sqrt(l2), Linf=linf, energy=energy,
                min_Er=min_er, active_cells=active_cells, time=time)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="XD directory containing analytic Gaussian runs")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    resolutions = (32, 40, 64, 80, 128)
    r0 = {n: reference(0, n) for n in resolutions}
    rf = {n: reference(STEPS, n) for n in resolutions}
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
