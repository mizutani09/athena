#!/usr/bin/env python3
"""Plot matched N64/N128 cube comparisons against uniform N256 cell averages."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent / 'results'
rows = list(csv.DictReader((out / 'guard_n128_vs_u256_20261214.csv').open()))
r = {(int(x['root_n']), x['mode']): x for x in rows}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 11, 'axes.labelsize': 11,
                     'axes.titlesize': 11, 'legend.fontsize': 8,
                     'lines.linewidth': 1.5, 'lines.markersize': 5,
                     'pdf.fonttype': 42})
styles = [('current', '#333333', 'o', 'Current'),
          ('guard', '#1f77b4', 's', 'Guarded quadratic'),
          ('cubic', '#d97706', '^', 'Cubic normal'),
          ('direct', '#a34c83', 'v', 'Direct face'),
          ('qifpi', '#7a55ad', 'P', r'Point QIF $\Pi$')]
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.1), constrained_layout=True)
for name, color, marker, label in styles:
    axs[0].plot([1.875*n**3/1e6 for n in (64, 128)],
                [float(r[n, name]['L1']) for n in (64, 128)],
                marker=marker, color=color, label=label)
for n, color in [(64, '.73'), (128, '.48')]:
    axs[0].scatter(n**3/1e6, float(r[n, 'uniform']['L1']), marker='x', s=60,
                   color=color, zorder=4, label=f'Uniform $N={n}$')
axs[0].set(xscale='log', yscale='log', xlabel='Active cells (millions)',
           ylabel=r'Volume-weighted $L_1$ vs uniform $N=256$',
           title='A finite numerical reference')
axs[0].set_xticks([64**3/1e6, 1.875*64**3/1e6, 128**3/1e6,
                  1.875*128**3/1e6], ['0.26', '0.49', '2.10', '3.93'])
axs[0].grid(alpha=.22, which='both')
axs[0].legend(frameon=False, ncol=2, fontsize=7)

for metric, color, marker, label in [('L1', '#1f77b4', 'o', r'$L_1$'),
                                     ('L2', '#d97706', 's', r'$L_2$'),
                                     ('Linf', '#25855a', '^', r'$L_\infty$')]:
    denom = float(r[128, 'current'][metric])
    axs[1].plot(range(5), [float(r[128, name][metric])/denom for name, *_ in styles],
                marker=marker, color=color, label=label)
axs[1].set_xticks(range(5), ['Current', 'Guard', 'Cubic', 'Direct', 'QIF $\\Pi$'],
                 rotation=25, ha='right')
axs[1].set(ylabel='Error / current error at root $N=128$',
           title='Matched finest $N=256$ comparison', ylim=(0.55, 1.05))
axs[1].axhline(1, color='.5', lw=.8, ls='--')
axs[1].grid(alpha=.22, axis='y')
axs[1].legend(frameon=False)
for ext in ('pdf', 'png'):
    fig.savefig(out / f'guard_n128_reference_20261214.{ext}', dpi=180)
plt.close(fig)
