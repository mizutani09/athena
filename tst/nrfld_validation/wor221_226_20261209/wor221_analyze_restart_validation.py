#!/usr/bin/env python3
"""Validate field output for all small-problem restart settings."""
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
    for run in sorted(a.raw.glob('validation_*/runs/*')):
        if not (run / 'exit_code.txt').exists():
            continue
        problem, pc, restart = re.fullmatch(
            r'(uniform|amr|varcoeff)_(none|mg_vcycle)_r(\d+)', run.name).groups()
        code = int((run / 'exit_code.txt').read_text())
        if code:
            raise RuntimeError(f'{run}: exit {code}')
        logs = (run / 'stdout.log').read_text()
        if ('FATAL ERROR' in logs or 'accepted_relaxed' in logs or
                'backtracking_exhausted' in logs or
                logs.count('[NR] status=converged') != 2):
            raise RuntimeError(f'{run}: nonlinear/acceptance check failed')
        residuals = [float(x) for x in re.findall(
            r'\[LINEAR_FGMRES\] iterations=\d+ relative_residual=([\d.eE+-]+)', logs)]
        if not residuals or max(residuals) > 1.000001e-10:
            raise RuntimeError(f'{run}: linear residual failed: {residuals}')
        hst = next((run / 'output').glob('*.hst'))
        with hst.open() as f:
            next(f)
            names = re.findall(r'\[\d+\]=([^\s]+)', next(f))
        values = np.loadtxt(hst, comments='#')
        if len(values) != 3:
            raise RuntimeError(f'{run}: expected initial + two final HST rows')
        column = {name: values[:, i] for i, name in enumerate(names)}
        files = sorted((run / 'output').glob('*.athdf'))
        if not files:
            raise RuntimeError(f'{run}: missing field HDF')
        with h5py.File(files[-1]) as f:
            er = np.asarray(f['user_out_var'][0], dtype=np.float64)
            time = float(f.attrs['Time'])
        mass_change = abs(column['mass'][-1]-column['mass'][0])/abs(column['mass'][0])
        er_change = abs(column['Er_volume'][-1]-column['Er_volume'][0])/abs(column['Er_volume'][0])
        expected = float(re.search(r'(?m)^tlim\s*=\s*([\d.eE+-]+)',
                                   (run / 'input.used').read_text()).group(1))
        row = dict(problem=problem, preconditioner=pc, restart=int(restart),
                   time=time, expected_time=expected, min_er=float(er.min()),
                   max_er=float(er.max()), mass_relative_change=mass_change,
                   er_relative_change=er_change,
                   max_true_linear_residual=max(residuals),
                   newton_solve_count=logs.count('[NR] status=converged'))
        rows.append(row)
        if not (abs(time-expected) < 1e-12*max(1., abs(expected)) and
                er.min() > 0 and mass_change < 1e-11 and er_change < 1e-10):
            raise RuntimeError(f'{run}: physical validation failed: {row}')
    if len(rows) != 36:
        raise RuntimeError(f'expected 36 controls, found {len(rows)}')
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / 'restart_field_validation.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'validated; max Er relative change',
          max(r['er_relative_change'] for r in rows))


if __name__ == '__main__':
    main()
