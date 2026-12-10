#!/usr/bin/env python3
"""Compare Gaussian-width and physical-dt controls using true residuals."""
import argparse
import csv
import itertools
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from wor221_analyze_full_history import D_CODE, final_profile, records


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def first_base(case, n):
    file = case / 'history/full_rank0.csv'
    with file.open() as stream:
        rows = np.loadtxt(itertools.islice(stream, n * 16 * 16), delimiter=',')
    assert np.all(rows[:, 1] == 1) and len(rows) == n * 16 * 16
    x = np.unique(rows[:, 6])
    return x, np.array([rows[rows[:, 6] == xi, 10].mean() for xi in x])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('series_A', type=Path)
    p.add_argument('series_B', type=Path)
    p.add_argument('series_C', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    roots = {'A': args.series_A, 'B': args.series_B, 'C': args.series_C}
    histories, summaries, modes = [], [], []
    for series, root in roots.items():
        for n in (64, 128, 256):
            stem = f'gaussian_uniform_n{n}' if series == 'A' else f'gaussian_{series}_uniform_n{n}'
            folder = root / stem
            reference, reference_dt, spread = final_profile(folder / 'reference')
            assert spread < 1e-10
            for method in ('none', 'mg'):
                case = folder / method
                logs = records(case)
                assert sorted(logs) == list(range(1, max(logs) + 1))
                x, base = first_base(case, n)
                strict = np.array([reference[round(float(xi), 13)] for xi in x])
                dt = logs[1]['dt']
                assert abs(dt - reference_dt) < 1e-13
                q = D_CODE * dt * n * n
                rhs = strict - base - q * (np.roll(strict-base, 1)
                                         - 2*(strict-base) + np.roll(strict-base, -1))
                power = abs(np.fft.rfft(rhs))**2
                power[1:-1] *= 2
                power /= power.sum()
                width = 0.07 * 64 / n if series == 'B' else 0.07
                for mode, fraction in enumerate(power):
                    modes.append(dict(series=series, n=n, method=method,
                                      mode=mode, wavelength_cells=(n/mode if mode else None),
                                      rhs_power_fraction=fraction))
                for iteration, log in sorted(logs.items()):
                    histories.append(dict(series=series, n=n, method=method,
                                          iteration=iteration,
                                          true_residual_native=log['true'],
                                          true_residual_volume=log['true_volume']))
                last = logs[max(logs)]
                summaries.append(dict(series=series, n=n, method=method,
                                      width=width, cells_per_sigma=width*n,
                                      dt_code=dt, diffusion_number=q,
                                      iterations=max(logs),
                                      final_true_residual=last['true'],
                                      rhs_power_m1_to_m5=power[1:6].sum(),
                                      rhs_power_m6_to_m12=power[6:13].sum(),
                                      rhs_power_m13_plus=power[13:].sum()))
    write_csv(args.output / 'width_dt_history.csv', histories)
    write_csv(args.output / 'width_dt_summary.csv', summaries)
    write_csv(args.output / 'width_dt_initial_modes.csv', modes)
    colors = {64: '#1b9e77', 128: '#d95f02', 256: '#7570b3'}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True,
                             constrained_layout=True)
    for ax, series in zip(axes, roots):
        for n in (64, 128, 256):
            for method in ('none', 'mg'):
                rows = [r for r in histories if r['series'] == series
                        and r['n'] == n and r['method'] == method]
                ax.semilogy([0] + [r['iteration'] for r in rows],
                            [1] + [r['true_residual_native'] for r in rows],
                            color=colors[n], ls='-' if method == 'none' else '--',
                            lw=1.2, label=f'N={n}, {method}')
        ax.set_title({'A': 'A: fixed width, fixed q',
                      'B': 'B: fixed cells/width, fixed q',
                      'C': 'C: fixed width, fixed dt'}[series])
        ax.set_xlabel('FGMRES iterations')
        ax.grid(alpha=.2, which='both')
    axes[0].set_ylabel('Native true relative residual')
    axes[-1].legend(fontsize=7, ncol=2, frameon=False)
    fig.savefig(args.output / 'width_dt_convergence.pdf')
    fig.savefig(args.output / 'width_dt_convergence.png', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True,
                             constrained_layout=True)
    for ax, series in zip(axes, roots):
        for n in (64, 128, 256):
            rows = [r for r in modes if r['series'] == series
                    and r['n'] == n and r['method'] == 'none' and r['mode'] > 0]
            ax.semilogy([r['mode'] for r in rows],
                        [max(r['rhs_power_fraction'], 1e-20) for r in rows],
                        color=colors[n], lw=1.2, label=f'N={n}')
        ax.set_title(f'Series {series}')
        ax.set_xlabel('Physical Fourier mode m')
        ax.grid(alpha=.2, which='both')
    axes[0].set_ylabel('Initial RHS power fraction')
    axes[-1].legend(fontsize=7, frameon=False)
    fig.savefig(args.output / 'width_dt_initial_spectrum.pdf')
    fig.savefig(args.output / 'width_dt_initial_spectrum.png', dpi=170)
    plt.close(fig)
    for row in summaries:
        print(row)


if __name__ == '__main__':
    main()
