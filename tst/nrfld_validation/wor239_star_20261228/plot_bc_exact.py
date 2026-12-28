#!/usr/bin/env python3
"""Visual comparison of full-PDE exact-fan errors and local work-law errors."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    fan = list(csv.DictReader((HERE/'rarefaction_errors.csv').open()))
    compression = list(csv.DictReader((HERE/'material_compression_exact.csv').open()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    ax = axes[0]
    for mode, marker in [('B', 'o'), ('C', 's')]:
        rows = sorted((row for row in fan if row['mode'] == mode
                       and row['variable'] == 'Er'), key=lambda row: int(row['n']))
        ax.loglog([int(row['n']) for row in rows], [float(row['l1']) for row in rows],
                  marker=marker, label=mode)
    ax.set_xlabel('Number of x cells')
    ax.set_ylabel('Radiation energy L1 error')
    ax.set_title('Exact rarefaction fan, density ratio 25')
    ax.grid(alpha=.25)
    ax.legend()
    ax = axes[1]
    ratio = [float(row['density_ratio']) for row in compression]
    b = [float(row['B_relative_error']) for row in compression]
    ax.semilogx(ratio, b, 'o-', label='B with fallback')
    ax.axhline(0, color='tab:green', ls='--', label='C (exact)')
    ax.axvspan(.1, .25, color='tab:red', alpha=.08, label='B fallback region')
    ax.set_xlabel('Material density ratio')
    ax.set_ylabel('Relative radiation energy error')
    ax.set_yscale('symlog', linthresh=.02)
    ax.set_title('Exact finite compression, fixed λ=1/3')
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE/'bc_exact_comparison.png', dpi=180)


if __name__ == '__main__':
    main()
