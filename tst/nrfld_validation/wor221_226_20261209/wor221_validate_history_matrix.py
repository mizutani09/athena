#!/usr/bin/env python3
"""Audit conservation, positivity, time, and ordinary acceptance for history runs."""
import argparse
import csv
from pathlib import Path
import re

import h5py
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    rows = []
    for folder in sorted(a.runs.glob('gaussian_*_n*')):
        for method in ('reference', 'none', 'mg'):
            case = folder / method
            if not case.is_dir():
                continue
            logs = (case / 'stdout.log').read_text()
            hst = next((case / 'output').glob('*.hst'))
            with hst.open() as f:
                header = [next(f) for _ in range(2)]
            names = re.findall(r'\[\d+\]=([^\s]+)', header[1])
            values = np.loadtxt(hst, comments='#')
            assert len(values) == 2, (case, values.shape)
            column = {name: values[:, i] for i, name in enumerate(names)}
            files = sorted((case / 'output').glob('*.athdf'))
            with h5py.File(files[-1]) as f:
                physical = np.asarray(f['user_out_var'][0], dtype=np.float64)
                t = float(f.attrs['Time'])
            nr = re.findall(r'\[NR\] status=converged iterations=(\d+)', logs)
            sol = re.findall(r'\[LINEAR_FGMRES\].*?relative_residual=([\d.eE+-]+)', logs)
            bad = any(w in logs for w in ('accepted_relaxed', 'backtracking_exhausted',
                                           'precision_floor_accept=1', 'inexact_accept=1',
                                           'stagnation_stop=1', 'roundoff_accepted=1'))
            mass = abs(column['mass'][-1]-column['mass'][0])/abs(column['mass'][0])
            er = abs(column['Er_volume'][-1]-column['Er_volume'][0])/abs(column['Er_volume'][0])
            row = dict(case=folder.name, method=method, time=t,
                       min_er=float(physical.min()), max_er=float(physical.max()),
                       mass_relative_change=mass, er_relative_change=er,
                       newton_iterations=','.join(nr),
                       max_true_linear_residual=max(map(float, sol)),
                       exceptional_acceptance=bad)
            rows.append(row)
            if not (nr == ['1'] and not bad and physical.min() > 0 and
                    mass < 1e-12 and er < 1e-11):
                raise RuntimeError(f'validation failed: {row}')
        times = [r['time'] for r in rows if r['case'] == folder.name]
        if max(times)-min(times) > 1e-14:
            raise RuntimeError(f'final time differs: {folder}: {times}')
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / 'history_validation.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'validated runs; max relative Er change',
          max(r['er_relative_change'] for r in rows))


if __name__ == '__main__':
    main()
