#!/usr/bin/env python3
"""Plot native uniform-grid iterate fields and their Fourier content."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from wor221_analyze_full_history import analytic, final_profile, read_iterates

STEPS = (0, 1, 2, 5, 10, 13, 16, 20)


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def profile(data, x, column):
    return np.array([np.mean(data[data[:, 6] == xi, column]) for xi in x])


def make_case(raw, n, output):
    folder = raw / f'gaussian_uniform_n{n}'
    reference, dt, spread = final_profile(folder / 'reference')
    assert spread < 1e-10
    iterates = read_iterates(folder / 'none')
    first = iterates[1]
    x = np.unique(first[:, 6])
    base = profile(first, x, 10)
    strict = np.array([reference[round(float(xi), 13)] for xi in x])
    dx = 1 / n
    spatial = analytic(x, np.full(n, dx), dt, 'be')
    apply = lambda u: u - 16 * (np.roll(u, 1) - 2*u + np.roll(u, -1))
    rhs = apply(strict - base)
    states = {}
    spatial_rows = []
    spectral_rows = []
    for step in STEPS:
        if step == 0:
            correction = np.zeros(n)
        else:
            correction = profile(iterates[step], x, 11)
        field = base + correction
        error_discrete = field - strict
        error_analytic = field - spatial
        spatial_difference = strict - spatial
        residual = rhs - apply(correction)
        states[step] = dict(error_discrete=error_discrete,
                            error_analytic=error_analytic,
                            true_residual=residual,
                            spatial_difference=spatial_difference)
        for i, xi in enumerate(x):
            spatial_rows.append(dict(n=n, iteration=step, x=xi, dx=dx,
                                     field=field[i], strict_discrete=strict[i],
                                     analytic_be_cell_average=spatial[i],
                                     error_discrete=error_discrete[i],
                                     error_analytic=error_analytic[i],
                                     true_residual=residual[i],
                                     spatial_difference=spatial_difference[i]))
        for mode in range(n // 2 + 1):
            spectral_rows.append(dict(n=n, iteration=step, mode=mode,
                                      wavelength=(1 / mode if mode else float('inf')),
                                      error_discrete_fourier=abs(np.fft.rfft(error_discrete)[mode]),
                                      true_residual_fourier=abs(np.fft.rfft(residual)[mode])))
    write_csv(output / f'uniform_n{n}_spatial.csv', spatial_rows)
    write_csv(output / f'uniform_n{n}_fourier.csv', spectral_rows)
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(STEPS)))
    fields = [('error_discrete', 'Error to converged discrete field'),
              ('error_analytic', 'Error to analytic BE cell average'),
              ('true_residual', 'True Schur residual'),
              ('spatial_difference', 'Discrete minus analytic BE')]
    fig, axes = plt.subplots(4, 2, figsize=(11.0, 10.0), sharex=True,
                             constrained_layout=True)
    for i, (field, title) in enumerate(fields):
        for step, color in zip(STEPS, colors):
            if field == 'spatial_difference' and step != 0:
                continue
            values = states[step][field]
            label = f'k={step}' if field != 'spatial_difference' else 'fixed'
            axes[i, 0].plot(x, values, color=color, lw=1.15, label=label)
            axes[i, 1].semilogy(x, np.maximum(abs(values), 1e-16),
                               color=color, lw=1.15)
        axes[i, 0].axhline(0, color='0.55', lw=0.5)
        axes[i, 0].set_ylabel(title)
        axes[i, 1].set_ylabel('Absolute value')
        axes[i, 0].grid(alpha=0.2)
        axes[i, 1].grid(alpha=0.2)
    for ax in axes[-1]:
        ax.set_xlabel('x / domain length')
    axes[0, 0].legend(ncol=4, fontsize=7, frameon=False)
    fig.suptitle(f'Uniform N={n}; direct cell-average iterates, q=16')
    fig.savefig(output / f'uniform_n{n}_spatial.pdf')
    fig.savefig(output / f'uniform_n{n}_spatial.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                             constrained_layout=True)
    for field, ax in [('true_residual', axes[0]),
                      ('error_discrete', axes[1])]:
        for step, color in zip(STEPS, colors):
            power = abs(np.fft.rfft(states[step][field]))
            ax.semilogy(np.arange(1, n // 2 + 1),
                        np.maximum(power[1:], 1e-16),
                        color=color, lw=1.15, label=f'k={step}')
        ax.set_ylabel('Fourier amplitude')
        ax.grid(alpha=0.2)
    axes[1].set_xlabel('Fourier mode m; wavelength = 1/m domain lengths')
    axes[0].legend(ncol=4, fontsize=7, frameon=False)
    fig.suptitle(f'Uniform N={n}; selected iteration spectra')
    fig.savefig(output / f'uniform_n{n}_fourier.pdf')
    fig.savefig(output / f'uniform_n{n}_fourier.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_runs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for n in (64, 128):
        make_case(args.raw_runs, n, args.output)


if __name__ == '__main__':
    main()
