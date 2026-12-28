#!/usr/bin/env python3
"""Plot the oblique x-face closure error against the analytic face value."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', type=Path)
    ap.add_argument('png', type=Path)
    args = ap.parse_args()
    rows = list(csv.DictReader(args.csv.open()))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout='constrained')
    for ax, rmax in zip(axes, (3.0, 100.0)):
        for method in ('A', 'B', 'C', 'D', 'D_normal_only'):
            selected = sorted((r for r in rows if r['field'] == 'oblique_3_4'
                               and float(r['rmax']) == rmax and r['axis'] == 'x'
                               and r['method'] == method and r['coefficient'] == 'lambda'
                               and r['side'] in ('L', 'common')
                               and r['region'] == 'block_face'),
                              key=lambda r: int(r['n']))
            ax.plot([int(r['n']) for r in selected],
                    [float(r['L1']) for r in selected], 'o-', label=method)
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set(title=f'$R_{{max}}={rmax:g}$', xlabel='cells per dimension',
               ylabel=r'boundary face $\lambda$ L1 error', xticks=(24, 48, 96, 192))
        ax.set_xticklabels(('24', '48', '96', '192'))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(True, which='both', alpha=0.25)
    axes[0].legend(ncol=2, fontsize=8)
    args.png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.png, dpi=180)


if __name__ == '__main__':
    main()
