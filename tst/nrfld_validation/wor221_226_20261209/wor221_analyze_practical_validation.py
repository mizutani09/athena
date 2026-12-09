#!/usr/bin/env python3
"""Check accepted 3-D MG fields and periodic integral budgets on XD."""
import argparse
import csv
from pathlib import Path
import re

import h5py
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    rows = []
    final_fields = {}
    for width in (8, 20, 64):
        run = a.raw / 'runs' / f'practical_mg_vcycle_r{width}'
        if not (run / 'complete.txt').exists():
            raise RuntimeError(f'incomplete {run}')
        log = (run / 'stdout.log').read_text()
        nr = re.findall(r'\[NR\] status=converged iterations=(\d+)', log)
        if len(nr) != 6 or any(flag in log for flag in
                               ('accepted_relaxed', 'backtracking_exhausted',
                                'inexact_accept=1', 'roundoff_accepted=1')):
            raise RuntimeError(f'nonlinear/acceptance failed: {run}')
        residuals = [float(v) for v in re.findall(
            r'\[LINEAR_FGMRES\] iterations=\d+ relative_residual=([\d.eE+-]+)', log)]
        if not residuals or max(residuals) > 1.00001e-8:
            raise RuntimeError(f'linear residual failed: {run}')
        hst = next((run / 'output').glob('*.hst'))
        with hst.open() as f:
            next(f)
            names = re.findall(r'\[\d+\]=([^\s]+)', next(f))
        values = np.loadtxt(hst, comments='#')
        column = {name: values[:, i] for i, name in enumerate(names)}
        files = sorted((run / 'output').glob('*.athdf'))
        if not files:
            raise RuntimeError(f'missing HDF {run}')
        with h5py.File(files[-1]) as f:
            fields = f['user_out_var']
            min_er = float(np.min(fields[0]))
            min_egas = float(np.min(fields[1]))
            final_fields[width] = np.asarray(fields[:], dtype=np.float64)
            time = float(f.attrs['Time'])
        total = column['tot-E'] + column['Erad']
        row = dict(restart=width, time=time, hst_rows=len(values),
                   min_er=min_er, min_egas=min_egas,
                   mass_relative_change=float(abs(column['mass'][-1]-column['mass'][0])
                                              /abs(column['mass'][0])),
                   total_energy_relative_change=float(abs(total[-1]-total[0])
                                                      /abs(total[0])),
                   max_true_relative_residual=max(residuals),
                   max_newton_iterations=max(map(int, nr)))
        rows.append(row)
        print(row, flush=True)
        if not (abs(time-6e-4) < 1e-13 and min_er > 0 and min_egas > 0 and
                row['mass_relative_change'] < 1e-8):
            raise RuntimeError(f'physical check failed: {row}')
    with a.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    comparison = []
    reference = final_fields[20]
    for width in (8, 64):
        difference = final_fields[width]-reference
        comparison.append(dict(restart=width, reference_restart=20,
                               relative_l2=float(np.linalg.norm(difference.ravel())
                                                 /np.linalg.norm(reference.ravel())),
                               max_abs=float(np.max(np.abs(difference)))))
    with a.out.with_name('practical_field_agreement.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison[0]),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(comparison)


if __name__ == '__main__':
    main()
