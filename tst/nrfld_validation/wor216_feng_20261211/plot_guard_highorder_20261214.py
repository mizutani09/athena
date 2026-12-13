#!/usr/bin/env python3
"""Paper-font comparison of experimental high-order 3-D cube stencils."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent / 'results'
rows = list(csv.DictReader((root / 'guard_highorder_cube_20261214.csv').open()))
lookup = {(int(r['contrast']), r['mode']): r for r in rows if r['contrast']}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 11, 'axes.labelsize': 11,
                     'axes.titlesize': 11, 'legend.fontsize': 8,
                     'lines.linewidth': 1.5, 'lines.markersize': 5,
                     'pdf.fonttype': 42})
styles = [('current', '#333333', 'o', '-'), ('guard', '#1f77b4', 's', '-'),
          ('cubic', '#d97706', '^', '-'), ('high', '#25855a', 'D', '--'),
          ('direct', '#a34c83', 'v', '--'), ('qifpi', '#7a55ad', 'P', ':'),
          ('qiflambda', '#b84040', 'X', ':')]
names = {'current': 'Current', 'guard': 'Guarded quadratic',
         'cubic': 'Cubic normal', 'high': 'Unguarded quadratic',
         'direct': 'Direct face', 'qifpi': 'Point QIF $\\Pi$',
         'qiflambda': 'Point QIF $\\Lambda$', 'uniform64': 'Uniform $N=64$'}
fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)
for mode, color, marker, linestyle in styles:
    xs, ys, bs = [], [], []
    for contrast in (1, 10, 100):
        row = lookup.get((contrast, mode))
        if row and row['status'] == 'returncode=0' and row['L1']:
            xs.append(contrast)
            ys.append(float(row['L1']))
            bs.append(float(row['L1_band']))
    if xs:
        axs[0].plot(xs, ys, marker=marker, color=color, linestyle=linestyle,
                    label=names[mode])
        axs[1].plot(xs, bs, marker=marker, color=color, linestyle=linestyle)
for ax, key in zip(axs, ('L1', 'L1_band')):
    xs, ys = [], []
    for c in (1, 10, 100):
        r = lookup.get((c, 'uniform64'))
        if r and r['status'] == 'returncode=0' and r[key]:
            xs.append(c); ys.append(float(r[key]))
    ax.plot(xs, ys, 'o--', color='.62', label=names['uniform64'])
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xticks([1, 10, 100], ['1', '10', '100'])
    ax.set_xlabel('Central-cube density / outer density')
    ax.grid(alpha=.22, which='both')
axs[0].set_ylabel(r'Volume-weighted $L_1$ vs uniform $N=128$')
axs[1].set_ylabel(r'Interface-band mean absolute error')
axs[0].set_title('Global 3-D error')
axs[1].set_title('Near the six cube faces')
axs[0].annotate('QIF $\\Lambda$ failed at 10', xy=(10, 3.0e-9),
                xytext=(1.2, 6.0e-8), fontsize=8,
                arrowprops={'arrowstyle': '->', 'color': '#b84040'}, color='#b84040')
axs[0].legend(frameon=False, ncol=2, loc='upper right', fontsize=7)
for ext in ('pdf', 'png'):
    fig.savefig(root / f'guard_highorder_cube_20261214.{ext}', dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.8, 4.1), constrained_layout=True)
for mode, color, marker, linestyle in styles:
    xs, ys = [], []
    for c in (1, 10, 100):
        r = lookup.get((c, mode))
        if r and r['status'] == 'returncode=0':
            xs.append(c); ys.append(int(r['fgmres_iterations']))
    if xs:
        ax.plot(xs, ys, marker=marker, color=color, linestyle=linestyle,
                label=names[mode])
ax.set_xscale('log')
ax.set_xticks([1, 10, 100], ['1', '10', '100'])
ax.set(xlabel='Central-cube density / outer density',
       ylabel='Total FGMRES iterations in 12 steps',
       title='Convergence of nonlinear FLD cube tests')
ax.grid(alpha=.22)
ax.legend(frameon=False, ncol=2, fontsize=8)
for ext in ('pdf', 'png'):
    fig.savefig(root / f'guard_highorder_iterations_20261214.{ext}', dpi=180)
plt.close(fig)
