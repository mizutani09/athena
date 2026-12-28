#!/usr/bin/env python3
"""Plot median per-step max-rank wall time and nested components."""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--case-label', help='Label to use instead of grid and amplitude')
    args = p.parse_args()
    groups = defaultdict(list)
    for row in csv.DictReader(args.csv.open()):
        case = (row['nx1'], row['nx2'], row['nx3'], row['amplitude'])
        groups[case, row['mode']].append(row)
    cases = sorted({case for case, _ in groups})
    labels, data = [], []
    for case in cases:
        for mode in 'BC':
            rows = groups[case, mode]
            def ms(name):
                return 1000*statistics.median(float(r[name])/int(r['measured_steps'])
                                              for r in rows)
            wall, explicit, fld = (ms(name) for name in
                                   ['wall_seconds', 'explicit_integrator_seconds',
                                    'fld_solve_seconds'])
            riemann, flux_other = ms('riemann_seconds'), ms('flux_other_seconds')
            data.append([riemann, flux_other, explicit-riemann-flux_other,
                         fld, wall-explicit-fld])
            if args.case_label:
                labels.append(f'{args.case_label}: {mode}')
            else:
                labels.append(f'{rows[0]["nx1"]}×{rows[0]["nx2"]}×{rows[0]["nx3"]}, '
                              f'a={rows[0]["amplitude"]}: {mode}')
    values = np.asarray(data)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = ['Riemann', 'other flux', 'other explicit', 'implicit FLD', 'remaining']
    colors = ['#d95f02', '#e6ab02', '#7570b3', '#1b9e77', '#bdbdbd']
    left = np.zeros(len(labels))
    for i, (name, color) in enumerate(zip(names, colors)):
        ax.barh(labels, values[:, i], left=left, label=name, color=color)
        left += values[:, i]
    ax.invert_yaxis()
    ax.set_xlabel('Median max-rank wall time per measured step (ms)')
    fig.legend(ncol=5, fontsize=8, loc='upper center', bbox_to_anchor=(.5, 1.01))
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0, 1, .93))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == '__main__':
    main()
