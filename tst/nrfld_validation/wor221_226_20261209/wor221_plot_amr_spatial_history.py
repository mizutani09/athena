#!/usr/bin/env python3
"""Plot active-leaf iteration error around fixed AMR interfaces."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from wor221_analyze_full_history import final_profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', type=Path, help='gaussian_amr_n128 run folder')
    p.add_argument('out', type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    reference, _, _ = final_profile(a.case / 'reference')
    wanted = {'none': {1, 5, 10, 20, 40, 60, 80, 95},
              'mg': {1, 3, 5, 7, 10}}
    records = []
    for method in ('none', 'mg'):
        grouped = defaultdict(lambda: [0., 0., 0.])
        for file in sorted((a.case / method / 'history').glob('full_rank*.csv')):
            with file.open() as stream:
                for row in csv.reader(stream):
                    iteration = int(row[1])
                    if iteration not in wanted[method]:
                        continue
                    x = round(float(row[6]), 13)
                    v = float(row[9])
                    phys = float(row[10]) + float(row[11])
                    e = phys - reference[x]
                    s = grouped[iteration, x]
                    s[0] += v
                    s[1] += v * e
                    s[2] += v * e * e
        for (iteration, x), (v, signed, square) in sorted(grouped.items()):
            records.append(dict(method=method, iteration=iteration, x=x,
                                signed_error=signed / v,
                                rms_error=(square / v) ** .5,
                                cell_volume_sum=v))
    with (a.out / 'amr_spatial_iteration_error.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
                         'pdf.fonttype': 42, 'axes.linewidth': 0.8,
                         'lines.linewidth': 1.3})
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.0), sharey=True,
                             constrained_layout=True)
    for ax, method in zip(axes, ('none', 'mg')):
        for iteration in sorted(wanted[method]):
            subset = [r for r in records if r['method'] == method and
                      r['iteration'] == iteration]
            if not subset:
                continue
            ax.semilogy([r['x'] for r in subset],
                        [max(r['rms_error'], 1e-17) for r in subset],
                        label=f'{iteration} iterations')
        for interface in (0.25, 0.75):
            ax.axvline(interface, color='0.3', ls=':', lw=1)
        ax.set_title('FGMRES ' + ('without PC' if method == 'none' else '+ MG'))
        ax.set_xlabel('$x$ (code units)')
        ax.set_xlim(0, 1)
        ax.grid(alpha=.2, which='both')
        ax.legend(fontsize=7, frameon=False, ncol=2)
    axes[0].set_ylabel('RMS error to strict discrete field')
    fig.savefig(a.out / 'wor221_amr_spatial_history.pdf')
    fig.savefig(a.out / 'wor221_amr_spatial_history.png', dpi=180)


if __name__ == '__main__':
    main()
