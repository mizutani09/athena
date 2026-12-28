#!/usr/bin/env python3
"""Compare nested, evolved oblique pulses at a common physical time."""
import argparse
import csv
import glob
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_evolved import solver_info
from analyze_oblique import measure, read_full, write_csv


def pair(run):
    paths = sorted(glob.glob(str(run/'*.uov_x_final.*.athdf')))
    if len(paths) < 2:
        raise RuntimeError(f'missing initial/final HDF5: {run}')
    return read_full(paths[0]), read_full(paths[-1])


def restrict(a, factor):
    if factor == 1:
        return a
    z, y, x = a.shape
    if any(n % factor for n in a.shape):
        raise RuntimeError('grid is not nested')
    return a.reshape(z//factor, factor, y//factor, factor,
                     x//factor, factor).mean(axis=(1, 3, 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--output-dir', type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    differences = []
    for contrast in ('r3_short', 'r100_short'):
        states = {}
        for method in ('A', 'D'):
            for n in (32, 64, 128):
                if n == 64:
                    run = args.root/'evolved_oblique'/f'{contrast}_block16_{method}'
                elif n == 32:
                    run = args.root/'evolved_convergence'/f'{contrast}_n32_b8_{method}'
                else:
                    run = args.root/'evolved_convergence'/f'{contrast}_n{n}_{method}'
                initial, final = pair(run)
                states[method, n] = final
                m0 = measure(*initial)
                m = measure(*final)
                m.update(contrast=contrast, method=method, n=n,
                         mass_rel=(m['mass']-m0['mass'])/m0['mass'],
                         energy_rel=(m['energy']-m0['energy'])/m0['energy'])
                m.update(solver_info(run/'run.log'))
                summaries.append(m)
            for low, high in ((32, 64), (64, 128), (32, 128)):
                tl, _, dl = states[method, low]
                th, _, dh = states[method, high]
                if abs(tl-th) > 1e-14:
                    raise RuntimeError('time mismatch')
                for q in ('rho', 'vel1', 'vel2', 'Pgas', 'Erad', 'lambda'):
                    fine = restrict(dh[q], high//low)
                    delta = np.abs(dl[q]-fine)
                    span = max(np.ptp(dh[q]), 1e-300)
                    differences.append(dict(contrast=contrast, method=method,
                                            low=low, high=high, quantity=q,
                                            L1=float(delta.mean()),
                                            Linf=float(delta.max()),
                                            L1_over_fine_span=float(delta.mean()/span)))
        for n in (32, 64, 128):
            _, _, a = states['A', n]
            _, _, d = states['D', n]
            for q in ('rho', 'vel1', 'vel2', 'Pgas', 'Erad', 'lambda'):
                delta = np.abs(a[q]-d[q])
                span = max(np.ptp(d[q]), 1e-300)
                differences.append(dict(contrast=contrast, method='A_vs_D',
                                        low=n, high=n, quantity=q,
                                        L1=float(delta.mean()),
                                        Linf=float(delta.max()),
                                        L1_over_fine_span=float(delta.mean()/span)))
    write_csv(args.output_dir/'xd_convergence_metrics.csv', summaries)
    write_csv(args.output_dir/'xd_convergence_comparison.csv', differences)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout='constrained')
    for ax, contrast in zip(axes, ('r3_short', 'r100_short')):
        for method in ('A', 'D'):
            for q, marker in (('rho', 'o'), ('Erad', 's')):
                rr = [r for r in differences if r['contrast'] == contrast
                      and r['method'] == method and r['quantity'] == q
                      and r['high'] == 2*r['low']]
                ax.plot([r['low'] for r in rr],
                        [r['L1_over_fine_span'] for r in rr],
                        marker+'-', label=f'{method} {q}')
        ax.set(xlabel='coarse x cells', ylabel='L1 / fine-field span',
               title=contrast, yscale='log', xticks=(32, 64))
        ax.grid(True, which='both', alpha=.25)
    axes[0].legend(fontsize=7)
    fig.savefig(args.output_dir/'xd_convergence.png', dpi=180)
    for r in differences:
        if r['quantity'] in ('rho', 'Erad'):
            print(r['contrast'], r['method'], r['low'], r['high'],
                  r['quantity'], f"{r['L1_over_fine_span']:.6g}")


if __name__ == '__main__':
    main()
