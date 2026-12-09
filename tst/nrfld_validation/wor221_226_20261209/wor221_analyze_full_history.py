#!/usr/bin/env python3
"""Reduce frozen-Schur histories to volume-weighted physical-field errors."""
import argparse
import csv
import math
from pathlib import Path
import re

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LIGHT = 2.99792458e10
D_CODE = LIGHT / (1e7 / 1e-7) ** 0.5 / (3 * 4.0 * 1e-7 * 4e10)
CENTER = 0.30
WIDTH = 0.07
BACKGROUND = 1.0
AMPLITUDE = 0.05
COLUMNS = ('solve', 'iteration', 'gid', 'k', 'j', 'i', 'x', 'y', 'z',
           'volume', 'base', 'correction')


def analytic(x: np.ndarray, width: np.ndarray, dt: float, mode: str) -> np.ndarray:
    """Exact cell mean of the periodic continuum diffusion/BE-space solution."""
    x = np.asarray(x)
    width = np.asarray(width)
    out = np.full_like(x, BACKGROUND + AMPLITUDE * math.sqrt(2 * math.pi) * WIDTH)
    for m in range(1, 129):
        k = 2 * math.pi * m
        coeff = (2 * AMPLITUDE * math.sqrt(2 * math.pi) * WIDTH
                 * math.exp(-0.5 * (WIDTH * k) ** 2))
        if coeff < 1e-18:
            break
        decay = (1 / (1 + D_CODE * dt * k * k) if mode == 'be'
                 else math.exp(-D_CODE * dt * k * k))
        out += coeff * decay * np.cos(k * (x - CENTER)) * np.sinc(m * width)
    return out


def final_profile(case: Path) -> tuple[dict[float, float], float, float]:
    files = sorted((case / 'output').glob('*.athdf'))
    if not files:
        raise RuntimeError(f'no HDF in {case}')
    with h5py.File(files[-1]) as f:
        e = np.asarray(f['user_out_var'][0], dtype=np.float64)
        x = np.broadcast_to(np.asarray(f['x1v'])[:, None, None, :], e.shape)
        t = float(f.attrs['Time'])
    xf = x.ravel()
    ef = e.ravel()
    profile = {}
    max_spread = 0.0
    for xi in np.unique(xf):
        values = ef[xf == xi]
        max_spread = max(max_spread, float(np.ptp(values)))
        profile[round(float(xi), 13)] = float(np.mean(values))
    return profile, t, max_spread


def records(case: Path) -> dict[int, dict[str, float]]:
    result = {}
    for line in (case / 'stdout.log').read_text().splitlines():
        if line.startswith('[WOR221_FULL_HISTORY]'):
            fields = dict(re.findall(r'(\w+)=([^\s]+)', line))
            result[int(fields['iter'])] = {key: float(value)
                                            for key, value in fields.items()
                                            if key not in ('solve', 'iter')}
    return result


def read_iterates(case: Path) -> dict[int, np.ndarray]:
    pieces = {}
    for file in sorted((case / 'history').glob('full_rank*.csv')):
        data = np.loadtxt(file, delimiter=',', dtype=np.float64)
        if data.ndim == 1:
            data = data[None, :]
        if data.shape[1] != len(COLUMNS):
            raise RuntimeError(f'bad history columns: {file}')
        for iteration in np.unique(data[:, 1].astype(int)):
            pieces.setdefault(int(iteration), []).append(data[data[:, 1] == iteration])
    return {n: np.concatenate(parts) for n, parts in pieces.items()}


def weighted_relative(a: np.ndarray, b: np.ndarray, v: np.ndarray,
                      denominator: np.ndarray) -> float:
    return float(np.sqrt(np.sum(v * (a - b) ** 2)
                         / np.sum(v * denominator ** 2)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    summaries = []
    for folder in sorted(a.runs.glob('gaussian_*_n*')):
        match = re.fullmatch(r'gaussian_(uniform|amr)_n(\d+)', folder.name)
        if not match:
            continue
        layout, n = match.group(1), int(match.group(2))
        reference, dt, spread = final_profile(folder / 'reference')
        if spread > 1e-10:
            raise RuntimeError(f'reference is not x-only: {folder}: {spread}')
        nr = re.findall(r'\[NR\] status=converged iterations=(\d+)',
                        (folder / 'reference/stdout.log').read_text())
        if nr != ['1']:
            raise RuntimeError(f'reference is not the first Schur update: {folder}: {nr}')
        for method in ('none', 'mg'):
            case = folder / method
            logs = records(case)
            iterates = read_iterates(case)
            if set(logs) != set(iterates):
                raise RuntimeError(f'missing history: {case}')
            last = None
            for iteration in sorted(iterates):
                data = iterates[iteration]
                keys = [round(x, 13) for x in data[:, 6]]
                try:
                    discrete = np.array([reference[key] for key in keys])
                except KeyError as exc:
                    raise RuntimeError(f'reference mesh mismatch: {case}: {exc}') from exc
                volume = data[:, 9]
                base = data[:, 10]
                physical = base + data[:, 11]
                width = np.cbrt(volume)
                spatial_be = analytic(data[:, 6], width, dt, 'be')
                continuum = analytic(data[:, 6], width, dt, 'continuous')
                contrast = spatial_be - BACKGROUND
                # The same contrast denominator is used for both physical errors.
                row = dict(layout=layout, finest_n=n, method=method,
                           iteration=iteration, dt_code=dt,
                           error_analytic_be=weighted_relative(
                               physical, spatial_be, volume, contrast),
                           error_analytic_continuous=weighted_relative(
                               physical, continuum, volume, contrast),
                           error_discrete=weighted_relative(
                               physical, discrete, volume, contrast),
                           discretization_floor=weighted_relative(
                               discrete, spatial_be, volume, contrast),
                           true_residual_volume=logs[iteration]['true_volume'],
                           true_residual_native=logs[iteration]['true'],
                           projected_residual=logs[iteration]['projected'],
                           algorithm_matvec=int(logs[iteration]['algorithm_matvec']),
                           preconditioner_calls=int(logs[iteration]['preconditioner_calls']),
                           min_physical=float(np.min(physical)))
                rows.append(row)
                last = row
            if last is None:
                raise RuntimeError(f'empty history: {case}')
            summaries.append(last.copy())
            if layout == 'uniform':
                data = iterates[max(iterates)]
                x = data[:, 6]
                base = data[:, 10]
                physical = base + data[:, 11]
                ux = np.unique(x)
                initial = np.array([np.mean(base[x == v]) for v in ux])
                final = np.array([np.mean(physical[x == v]) for v in ux])
                m = np.fft.fftfreq(n, d=1 / n)
                lam = 4 * np.sin(np.pi * m / n) ** 2 * n ** 2
                fourier = np.fft.ifft(np.fft.fft(initial)
                                        / (1 + D_CODE * dt * lam)).real
                summaries[-1]['fourier_discrete_relative_rms'] = float(
                    np.linalg.norm(final-fourier)/np.linalg.norm(fourier))
            else:
                summaries[-1]['fourier_discrete_relative_rms'] = float('nan')
            print(layout, n, method, 'iterations', last['iteration'],
                  'true_volume', last['true_residual_volume'],
                  'analytic_BE', last['error_analytic_be'],
                  'discrete_error', last['error_discrete'])

    if not rows:
        raise RuntimeError('no runs found')
    for filename, data in [('convergence_history.csv', rows),
                           ('convergence_summary.csv', summaries)]:
        with (a.out / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]),
                                    lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    colors = {64: '#1b9e77', 128: '#d95f02', 256: '#7570b3'}
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.1), sharex='row',
                             constrained_layout=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
                         'pdf.fonttype': 42, 'axes.linewidth': 0.8,
                         'lines.linewidth': 1.35})
    for row_idx, layout in enumerate(('uniform', 'amr')):
        for n in sorted({r['finest_n'] for r in rows if r['layout'] == layout}):
            for method in ('none', 'mg'):
                group = [r for r in rows if r['layout'] == layout
                         and r['finest_n'] == n and r['method'] == method]
                if not group:
                    continue
                style = '-' if method == 'none' else '--'
                marker = 'o' if method == 'none' else 's'
                label = rf'$N_{{x,\mathrm{{fine}}}}={n}$, ' + ('no PC' if method == 'none' else 'MG')
                for col, field in enumerate(('error_analytic_be', 'error_discrete',
                                             'true_residual_volume')):
                    axes[row_idx, col].semilogy(
                        [r['iteration'] for r in group],
                        [max(r[field], 1e-16) for r in group],
                        linestyle=style, color=colors[n], marker=marker,
                        markevery=max(1, len(group) // 9), markersize=2.4,
                        label=label)
    for col, title in enumerate(('Error to analytic BE profile',
                                 'Error to converged discrete field',
                                 'True relative residual')):
        axes[0, col].set_title(title)
    axes[0, 0].set_ylabel('Uniform: relative $L_2$')
    axes[1, 0].set_ylabel('AMR: relative $L_2$')
    for ax in axes[1, :]:
        ax.set_xlabel('FGMRES iterations')
    for ax in axes.ravel():
        ax.grid(alpha=0.2, which='both')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3,
               frameon=False, fontsize=8)
    fig.savefig(a.out / 'wor221_convergence_six_panel.pdf')
    fig.savefig(a.out / 'wor221_convergence_six_panel.png', dpi=180)


if __name__ == '__main__':
    main()
