#!/usr/bin/env python3
"""Diagnostic RK2/VL2 plots from the matched comparison CSV."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = list(csv.DictReader((HERE / 'rk2_vl2_comparison.csv').open()))
NS = np.array([64, 128, 256, 512])
CAPS = {64: .002, 128: .001, 256: .0005, 512: .00025}
COLORS = {'vl2': '#0072B2', 'rk2': '#D55E00'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.labelsize': 10, 'axes.titlesize': 10,
                     'legend.fontsize': 9, 'lines.linewidth': 1.7,
                     'pdf.fonttype': 42, 'savefig.dpi': 220})


def standard(case, mode, n):
    found = [r for r in ROWS if r['case'] == case and r['mode'] == mode
             and int(r['nx']) == n and float(r['amplitude']) == 1e-5
             and abs(float(r['dt_cap']) - CAPS[n]) < 1e-10]
    assert len(found) == 1, (case, mode, n, len(found))
    return found[0]


def save(fig, stem):
    for ext in ('png', 'pdf'):
        fig.savefig(HERE / f'{stem}.{ext}', bbox_inches='tight')
    plt.close(fig)


fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), layout='constrained')
for ax, (case, mode) in zip(axes.flat,
                            [('strong', 'fast'), ('strong', 'slow'),
                             ('weak', 'fast'), ('weak', 'slow')]):
    rr = [standard(case, mode, n) for n in NS]
    for integrator in ('vl2', 'rk2'):
        ax.plot(NS, [100 * float(r[f'gamma_relative_error_{integrator}'])
                     for r in rr], marker='o' if integrator == 'vl2' else 's',
                linestyle='-' if integrator == 'vl2' else '--',
                markersize=7 if integrator == 'vl2' else 4,
                markerfacecolor=(COLORS[integrator] if integrator == 'vl2'
                                 else 'white'),
                color=COLORS[integrator], label=integrator.upper(), zorder=3)
    ax.plot(NS, 18 * (NS / 64) ** -1, '--', color='#59636d',
            linewidth=1.2, label=r'$N^{-1}$ guide', zorder=1)
    ax.set(xlabel='cells per wavelength',
           ylabel='damping-rate excess [%]',
           title=f'{case.capitalize()} radiation · {mode}')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.grid(alpha=.2, which='both')
axes[0, 0].legend(frameon=False)
save(fig, 'rk2_vl2_magnetosonic_damping')

fig, axes = plt.subplots(1, 3, figsize=(12.3, 3.6), layout='constrained')
rr = [standard('weak', 'alfven', n) for n in NS]
for ax, field, title, guide in [
    (axes[0], 'final_complex_error', 'Complex Fourier error', 2),
    (axes[1], 'final_amplitude_error', 'Amplitude error', 3),
    (axes[2], 'phase_speed_relative_error', 'Phase-speed error', 2),
]:
    for integrator in ('vl2', 'rk2'):
        values = [abs(float(r[f'{field}_{integrator}'])) for r in rr]
        ax.plot(NS, values, 'o-', color=COLORS[integrator],
                label=integrator.upper(), zorder=3)
    base = max(abs(float(rr[0][f'{field}_{it}'])) for it in ('vl2', 'rk2'))
    ax.plot(NS, base * (NS / 64) ** (-guide), '--', color='#59636d',
            linewidth=1.2, label=rf'$N^{{-{guide}}}$ guide', zorder=1)
    ax.set(xlabel='cells per wavelength', ylabel='relative error', title=title)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.grid(alpha=.2, which='both')
axes[0].legend(frameon=False)
save(fig, 'rk2_vl2_alfven_errors')

fig, ax = plt.subplots(figsize=(6.2, 4.2), layout='constrained')
for n, marker in [(64, 'o'), (512, 's')]:
    rr = sorted((r for r in ROWS if r['case'] == 'strong'
                 and r['mode'] == 'fast' and int(r['nx']) == n
                 and float(r['amplitude']) == 1e-5),
                key=lambda r: float(r['dt_cap']))
    assert len(rr) == 2
    for integrator in ('vl2', 'rk2'):
        ax.plot([float(r[f'mean_dt_{integrator}_code']) for r in rr],
                [100 * float(r[f'gamma_relative_error_{integrator}'])
                 for r in rr], marker=marker, color=COLORS[integrator],
                linestyle='-' if integrator == 'vl2' else '--',
                markersize=8 if integrator == 'vl2' else 5,
                markerfacecolor=(COLORS[integrator] if integrator == 'vl2'
                                 else 'white'),
                label=f'{integrator.upper()}, N={n}', zorder=3)
ax.set(xlabel='mean timestep [code time]',
       ylabel='damping-rate excess [%]',
       title='Strong fast · fixed-grid timestep control')
ax.set_xscale('log')
ax.set_yscale('log')
ax.grid(alpha=.2, which='both')
ax.legend(frameon=False)
save(fig, 'rk2_vl2_fixed_n_timestep')
