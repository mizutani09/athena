#!/usr/bin/env python3
"""Compare saved old/new solar restart outputs despite evolving HDF variable lists."""

import argparse
import json
from pathlib import Path
import re

import h5py
import numpy as np


def names(values):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in values]


def final(root, mode, kind):
    matches = sorted((root/mode/'out').glob(f'*.{kind}.*.athdf'))
    if not matches:
        raise ValueError((mode, kind))
    return matches[-1]


def layout(hdf):
    varnames = names(hdf.attrs['VariableNames'])
    datasets = names(hdf.attrs['DatasetNames'])
    counts = [int(x) for x in hdf.attrs['NumVariables']]
    if sum(counts) != len(varnames):
        raise ValueError('variable metadata mismatch')
    result = {}
    index = 0
    for dataset, count in zip(datasets, counts):
        for local in range(count):
            result[varnames[index]] = (dataset, local)
            index += 1
    return result


def compare(reference, candidate):
    with h5py.File(reference) as a, h5py.File(candidate) as b:
        ka = [(int(level), *map(int, location)) for level, location in
              zip(a['Levels'][:], a['LogicalLocations'][:])]
        kb = [(int(level), *map(int, location)) for level, location in
              zip(b['Levels'][:], b['LogicalLocations'][:])]
        if len(ka) != len(set(ka)) or set(ka) != set(kb):
            raise AssertionError('MeshBlock topology mismatch')
        order = {key: i for i, key in enumerate(kb)}
        la, lb = layout(a), layout(b)
        common = sorted(la.keys() & lb.keys())
        if not common:
            raise AssertionError('no common fields')
        rows = {}
        for name in common:
            da, ia = la[name]
            db, ib = lb[name]
            row = {'max_abs': 0.0, 'field_scale': 0.0, 'sum_abs': 0.0,
                   'sum_reference_abs': 0.0, 'nonfinite_cells': 0, 'cells': 0}
            for i, key in enumerate(ka):
                x = np.asarray(a[da][ia, i])
                y = np.asarray(b[db][ib, order[key]])
                if x.shape != y.shape:
                    raise AssertionError((name, key, x.shape, y.shape))
                finite = np.isfinite(x) & np.isfinite(y)
                row['cells'] += x.size
                row['nonfinite_cells'] += int(x.size - np.count_nonzero(finite))
                if not finite.all():
                    continue
                d = np.abs(x-y)
                row['max_abs'] = max(row['max_abs'], float(np.max(d)))
                row['field_scale'] = max(row['field_scale'], float(np.max(np.abs(x))))
                row['sum_abs'] += float(np.sum(d))
                row['sum_reference_abs'] += float(np.sum(np.abs(x)))
            row['max_relative_to_field_scale'] = row['max_abs']/max(row['field_scale'], 1e-300)
            row['l1_relative'] = row['sum_abs']/max(row['sum_reference_abs'], 1e-300)
            if row['nonfinite_cells']:
                raise AssertionError((name, row['nonfinite_cells']))
            rows[name] = row
        return {
            'reference_time': float(a.attrs['Time']),
            'candidate_time': float(b.attrs['Time']),
            'time_difference': float(b.attrs['Time']-a.attrs['Time']),
            'reference_cycle': int(a.attrs['NumCycles']),
            'candidate_cycle': int(b.attrs['NumCycles']),
            'blocks': len(ka),
            'reference_precision': {name: str(a[la[name][0]].dtype) for name in common},
            'candidate_precision': {name: str(b[lb[name][0]].dtype) for name in common},
            'reference_only_fields': sorted(la.keys()-lb.keys()),
            'candidate_only_fields': sorted(lb.keys()-la.keys()),
            'variables': rows,
        }


def metrics(root, mode):
    log = (root/mode/'stdout.log').read_text()
    if 'FATAL ERROR' in log or 'Terminating on cycle limit' not in log:
        raise AssertionError((mode, 'termination'))
    nr = [dict(re.findall(r'(\w+)=([^\s]+)', line)) for line in log.splitlines()
          if line.startswith('[NR] status=')]
    physical = [row for row in nr if row['status'] != 'dt_zero_initialization']
    if not physical or any(row['status'] != 'converged' for row in physical):
        raise AssertionError((mode, nr))
    linear = [dict(re.findall(r'(\w+)=([^\s]+)', line)) for line in log.splitlines()
              if line.startswith('[LINEAR_FGMRES] ')]
    if not linear:
        raise AssertionError((mode, 'no FGMRES output'))
    for row in linear:
        value = float(row['relative_residual'])
        inexact = row.get('inexact_accept', '0') == '1'
        limit = float(row['inexact_cap'] if inexact else row['target'])
        if not np.isfinite(value) or value > limit*(1.0+1e-12):
            raise AssertionError((mode, row))
    steps = [(int(cycle), float(time)) for cycle, time in
             re.findall(r'^cycle=(\d+) time=([^\s]+)', log, re.M)]
    if not steps:
        raise AssertionError((mode, 'no step times'))
    return {
        'newton_calls': len(physical),
        'max_newton_final_l2': max(float(x['final_l2']) for x in physical),
        'linear_calls': len(linear),
        'max_true_relative_residual': max(float(x['relative_residual']) for x in linear),
        'inexact_accepts': sum(x.get('inexact_accept', '0') == '1' for x in linear),
        'step_times': steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--single-output', action='store_true',
                        help='compare final fields when the one-step run wrote only one snapshot')
    args = parser.parse_args()
    root = args.root.resolve()
    report = {'source_tree': (root/'src_tree.txt').read_text().strip(),
              'old': metrics(root, 'old'), 'new': metrics(root, 'new'),
              'comparison': {}, 'first_step_comparison': {}}
    for kind in ('prim_full', 'uov_full'):
        report['comparison'][kind] = compare(final(root, 'old', kind),
                                              final(root, 'new', kind))
        old_files = sorted((root/'old'/'out').glob(f'*.{kind}.*.athdf'))
        new_files = sorted((root/'new'/'out').glob(f'*.{kind}.*.athdf'))
        if len(old_files) < 2 or len(new_files) < 2:
            if not args.single_output:
                raise AssertionError((kind, 'expected two output cycles'))
        else:
            report['first_step_comparison'][kind] = compare(old_files[0], new_files[0])
    (root/'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'old': report['old'], 'new': report['new'],
                      'field_counts': {k: len(v['variables']) for k, v in
                                       report['comparison'].items()}}, indent=2))


if __name__ == '__main__':
    main()
