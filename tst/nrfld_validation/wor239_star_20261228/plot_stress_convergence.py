#!/usr/bin/env python3
"""Plot B/C self-convergence and their mutual gap for variable-lambda shocks."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


def rows(path, field):
    with path.open(newline='') as stream:
        return [row for row in csv.DictReader(stream) if row['field'] == field]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ordinary', type=Path, required=True)
    parser.add_argument('--contrast', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7), sharey=False)
    for col, (title, path) in enumerate([
        ('Equal initial density', args.ordinary),
        ('Initial density ratio 1000', args.contrast),
    ]):
        for row, field in enumerate(('Er', 'gas_energy')):
            ax = axes[row, col]
            data = rows(path, field)
            for mode, color in [('B', '#2457a7'), ('C', '#d27412')]:
                selected = sorted((int(r['n']), float(r['l1'])) for r in data
                                  if r['comparison'] == 'N_vs_2N' and r['mode'] == mode)
                ax.loglog([x for x, _ in selected], [y for _, y in selected],
                          marker='o', color=color, label=f'{mode}: N vs 2N')
            selected = sorted((int(r['n']), float(r['l1'])) for r in data
                              if r['comparison'] == 'B_vs_C')
            ax.loglog([x for x, _ in selected], [y for _, y in selected],
                      marker='s', linestyle=':', color='#555555', label='B vs C')
            ax.set(title=title if row == 0 else '', xlabel='Grid cells N',
                   ylabel=f'{field} mean absolute difference')
            ns = sorted({int(r['n']) for r in data})
            ax.set_xticks(ns)
            ax.set_xticklabels([str(n) for n in ns], fontsize=8)
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(ns[0]*.85, ns[-1]*1.15)
            ax.grid(which='both', alpha=.25)
            ax.legend(fontsize=8)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == '__main__':
    main()
