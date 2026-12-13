#!/usr/bin/env python3
"""Analyze matched XD cube tests; numerical uniform N128 is not an exact solution."""
import argparse
import csv
import re
from pathlib import Path

import h5py
import numpy as np

from analyze_central_cube_20261213 import metrics, uniform


def final_hdf(folder):
    files = sorted(folder.glob('*.fields.*.athdf'))
    if not files:
        return None
    return files[-1]


def solver(folder):
    text = (folder / 'mpi-0.log').read_text() if (folder / 'mpi-0.log').exists() else ''
    nr = [(s, int(n)) for s, n in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)', text)
          if s != 'dt_zero_initialization']
    fg = [(int(n), float(r)) for n, r in re.findall(
        r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)', text)]
    # This log field is the configured cycles per preconditioner call, not an
    # observed count of preconditioner applications. Do not sum it.
    mg = {int(n) for n in re.findall(r'\[LINEAR_FGMRES\][^\n]* mg_vcycles=(\d+)', text)}
    time = (folder / 'time.txt').read_text() if (folder / 'time.txt').exists() else ''
    match = re.search(r'wall_seconds=([0-9.]+)', time)
    steps = len(nr)
    history = sorted(folder.glob('*.hst'))
    drift = np.nan
    if history:
        data = np.loadtxt(history[0], comments='#')
        data = np.atleast_2d(data)
        total = data[:, 9] + data[:, 11] if 'coupled' in folder.name else data[:, 11]
        drift = float(np.max(np.abs(total-total[0]))/abs(total[0]))
    return dict(steps=steps, converged=bool(nr) and all(s == 'converged' for s, _ in nr),
                newton_iterations=sum(n for _, n in nr),
                fgmres_iterations=sum(n for n, _ in fg),
                mg_vcycles_per_preconditioner_call=(next(iter(mg)) if len(mg)==1 else np.nan),
                energy_relative_drift=drift,
                max_true_linear_relative_residual=max((r for _, r in fg), default=np.nan),
                retry_count=text.count('[NR_TANGENTIAL_FULL_RETRY]'),
                wall_seconds=float(match.group(1)) if match else np.nan)


def state(path):
    if path is None:
        return dict(min_Er=np.nan, max_Er=np.nan, total_Er=np.nan,
                    total_gas_energy=np.nan, blocks=0)
    with h5py.File(path) as h:
        er = h['user_out_var'][0]
        levels = h['Levels'][:]
        volume = np.empty(len(levels))
        for b in range(len(levels)):
            volume[b] = np.prod([h[f'x{i}f'][b, 1] - h[f'x{i}f'][b, 0]
                                 for i in (1, 2, 3)])
        return dict(min_Er=float(np.min(er)), max_Er=float(np.max(er)),
                    total_Er=float(np.sum(er.sum(axis=(1, 2, 3)) * volume)),
                    total_gas_energy=np.nan, blocks=len(levels))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('study', type=Path)
    parser.add_argument('old_reference', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = []
    for contrast in (1, 10, 100):
        refdir = args.study / f'reference_{contrast}_uniform128'
        if contrast == 10 and not refdir.exists():
            refdir = args.old_reference / 'main_sharp_cube10_uniform128_uniform'
        refpath = final_hdf(refdir)
        reference = uniform(refpath) if refpath and (refdir / 'status.txt').read_text().strip() == 'returncode=0' else None
        modes = [('contrast', name) for name in ('current', 'guard', 'cubic')]
        if contrast in (10, 100):
            modes += [('stencil', name) for name in ('high', 'direct', 'qifpi', 'qiflambda')]
        for prefix, mode in modes:
            folder = args.study / f'{prefix}_{contrast}_{mode}'
            status = (folder / 'status.txt').read_text().strip() if (folder / 'status.txt').exists() else 'missing'
            path = final_hdf(folder)
            row = dict(contrast=contrast, mode=mode, status=status,
                       reference=str(refpath) if reference is not None else '')
            row.update(solver(folder))
            row.update(state(path))
            if reference is not None and path is not None and status == 'returncode=0':
                row.update(metrics(path, reference))
            rows.append(row)
        coarse = (args.study / 'reference_10_uniform64' if contrast == 10
                  else args.study / f'coarse_{contrast}_uniform64')
        if contrast == 10 and not coarse.exists():
            coarse = args.old_reference / 'main_sharp_cube10_uniform64_uniform'
        status = (coarse / 'status.txt').read_text().strip() if (coarse / 'status.txt').exists() else 'missing'
        path = final_hdf(coarse)
        row = dict(contrast=contrast, mode='uniform64', status=status,
                   reference=str(refpath) if reference is not None else '')
        row.update(solver(coarse))
        row.update(state(path))
        if reference is not None and path is not None and status == 'returncode=0':
            row.update(metrics(path, reference))
        rows.append(row)
    for geometry in ('static', 'adaptive'):
        for physics in ('radiation', 'coupled'):
            folder = args.study / f'dyn_{geometry}_{physics}'
            status = (folder / 'status.txt').read_text().strip() if (folder / 'status.txt').exists() else 'missing'
            files = sorted(folder.glob('*.fields.*.athdf'))
            row = dict(contrast=10, mode=f'dyn_{geometry}_{physics}', status=status,
                       reference='')
            row.update(solver(folder))
            row.update(state(files[-1] if files else None))
            if files:
                initial = state(files[0])
                row['Er_relative_drift'] = ((row['total_Er'] - initial['total_Er'])
                                            / initial['total_Er'])
            rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row['mode'], row['contrast'], row['status'], row.get('L1'),
              row['min_Er'], row['newton_iterations'], row['fgmres_iterations'])


if __name__ == '__main__':
    main()
