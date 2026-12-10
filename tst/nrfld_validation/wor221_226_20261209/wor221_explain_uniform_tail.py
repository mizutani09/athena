#!/usr/bin/env python3
"""Fourier audit and independent 1-D GMRES control for Figure A's uniform tail."""
import argparse
import csv
from pathlib import Path

import numpy as np

from wor221_analyze_full_history import final_profile


def gmres_iterations(rhs, apply, restart, tolerance=1e-10):
    n = len(rhs)
    x = np.zeros(n)
    bnorm = np.linalg.norm(rhs)
    iteration = 0
    while iteration < 256:
        residual = rhs - apply(x)
        beta = np.linalg.norm(residual)
        v = np.zeros((n, restart + 1))
        h = np.zeros((restart + 1, restart))
        v[:, 0] = residual / beta
        for j in range(restart):
            w = apply(v[:, j])
            for _ in range(2):  # match native twice-MGS Arnoldi
                for i in range(j + 1):
                    product = v[:, i] @ w
                    h[i, j] += product
                    w -= product * v[:, i]
            h[j + 1, j] = np.linalg.norm(w)
            if h[j + 1, j] > 1e-15:
                v[:, j + 1] = w / h[j + 1, j]
            right = np.zeros(j + 2)
            right[0] = beta
            y = np.linalg.lstsq(h[:j + 2, :j + 1], right, rcond=None)[0]
            candidate = x + v[:, :j + 1] @ y
            iteration += 1
            if np.linalg.norm(rhs - apply(candidate)) / bnorm <= tolerance:
                return iteration
        x = candidate
    raise RuntimeError('independent GMRES did not converge')


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def first_cycle_harmonic_ritz(rhs, apply, steps=16):
    """Return the low harmonic Ritz values of an independent Arnoldi cycle."""
    n = len(rhs)
    v = np.zeros((n, steps + 1))
    h = np.zeros((steps + 1, steps))
    v[:, 0] = rhs / np.linalg.norm(rhs)
    for j in range(steps):
        w = apply(v[:, j])
        for _ in range(2):
            for i in range(j + 1):
                product = v[:, i] @ w
                h[i, j] += product
                w -= product * v[:, i]
        h[j + 1, j] = np.linalg.norm(w)
        v[:, j + 1] = w / h[j + 1, j]
    square = h[:steps, :steps]
    last = np.zeros(steps)
    last[-1] = 1.0
    harmonic = square + h[steps, steps - 1]**2 * np.outer(
        np.linalg.solve(square.T, last), last)
    return np.sort(np.linalg.eigvals(harmonic).real)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('history_runs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spectral = []
    model = []
    early = []
    ritz = []
    for n in (64, 128, 256):
        folder = args.history_runs / f'gaussian_uniform_n{n}'
        reference, _, spread = final_profile(folder / 'reference')
        assert spread < 1e-10
        data = np.loadtxt(folder / 'none/history/full_rank0.csv', delimiter=',')
        first = data[data[:, 1] == 1]
        x = np.unique(first[:, 6])
        base = np.array([first[first[:, 6] == xi, 10].mean() for xi in x])
        strict = np.array([reference[round(float(xi), 13)] for xi in x])
        # All tests have q=D*dt/dx^2=16 at the finest resolution.
        def apply(u):
            return u - 16 * (np.roll(u, 1) - 2*u + np.roll(u, -1))
        rhs = apply(strict - base)
        initial_modes = np.fft.rfft(rhs)
        for iteration in (10, 12, 13, 14, 15, 16, 18, 20, 25):
            row = data[data[:, 1] == iteration]
            correction = np.array([row[row[:, 6] == xi, 11].mean() for xi in x])
            residual = rhs - apply(correction)
            power = abs(np.fft.rfft(residual))**2
            power[1:-1] *= 2
            power /= power.sum()
            relative = np.linalg.norm(residual) / np.linalg.norm(rhs)
            if iteration in (10, 20, 25):
                spectral.append(dict(n=n, iteration=iteration,
                                     true_relative_residual=relative,
                                     residual_power_m1_to_m5=power[1:6].sum(),
                                     residual_power_m6_to_m12=power[6:13].sum(),
                                     residual_power_m13_plus=power[13:].sum()))
            if iteration <= 20:
                early.append(dict(n=n, iteration=iteration,
                                  true_relative_residual=relative,
                                  residual_power_m1_to_m5=power[1:6].sum(),
                                  low_mode_norm_relative_rhs=relative *
                                  np.sqrt(power[1:6].sum()),
                                  mode_1_attenuation=abs(np.fft.rfft(residual)[1] /
                                                         initial_modes[1])))
        roots = first_cycle_harmonic_ritz(rhs, apply)
        for m in range(1, 6):
            ritz.append(dict(n=n, iteration=16, mode=m,
                             discrete_eigenvalue=1 + 64 * np.sin(np.pi * m / n)**2,
                             independent_harmonic_ritz=roots[m - 1]))
        for width in (20, 64):
            model.append(dict(n=n, restart=width,
                              iterations_to_1e_minus_10=gmres_iterations(
                                  rhs, apply, width)))
    write_csv(args.output / 'uniform_tail_fourier.csv', spectral)
    write_csv(args.output / 'uniform_tail_model.csv', model)
    write_csv(args.output / 'uniform_pre_restart_spectrum.csv', early)
    write_csv(args.output / 'uniform_pre_restart_ritz.csv', ritz)
    print('Fourier residual at iteration 20:')
    for row in spectral:
        if row['iteration'] == 20:
            print(row)
    print('Independent GMRES counts:', model)


if __name__ == '__main__':
    main()
