#!/usr/bin/env python3
"""Compare direct/restarted FLD fields by logical block location and level."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


def output_at(folder, index=-1):
    files = sorted(folder.glob('*.fields.*.athdf'))
    if not files:
        return None
    return files[index]


def blocks(path):
    with h5py.File(path) as h:
        loc = h['LogicalLocations'][:]
        levels = h['Levels'][:]
        arr = h['user_out_var'][:]
        fields = {tuple(map(int, (*loc[b], levels[b]))): arr[:, b]
                  for b in range(len(levels))}
        return float(h.attrs['Time']), fields, dict(
            blocks=len(levels), fine_blocks=int(np.count_nonzero(levels)))


def compare(a, b):
    ta, fa, ma = blocks(a)
    tb, fb, mb = blocks(b)
    if fa.keys() != fb.keys():
        return dict(time_a=ta, time_b=tb, **{f'a_{k}': v for k, v in ma.items()},
                    **{f'b_{k}': v for k, v in mb.items()},
                    same_topology=False, max_abs=np.nan)
    maximum = max(float(np.max(np.abs(fa[key] - fb[key]))) for key in fa)
    return dict(time_a=ta, time_b=tb, **{f'a_{k}': v for k, v in ma.items()},
                **{f'b_{k}': v for k, v in mb.items()},
                same_topology=True, max_abs=maximum)


def radiation_l1(a, b):
    with h5py.File(a) as x, h5py.File(b) as y:
        ix = {tuple(map(int, (*x['LogicalLocations'][i], x['Levels'][i]))): i
              for i in range(len(x['Levels']))}
        iy = {tuple(map(int, (*y['LogicalLocations'][i], y['Levels'][i]))): i
              for i in range(len(y['Levels']))}
        if ix.keys() != iy.keys():
            return np.nan
        total, volume = 0., 0.
        for key, i in ix.items():
            j = iy[key]
            diff = np.abs(x['user_out_var'][0, i] - y['user_out_var'][0, j])
            cell_volume = np.prod([x[f'x{axis}f'][i, 1] - x[f'x{axis}f'][i, 0]
                                   for axis in (1, 2, 3)])
            total += diff.sum() * cell_volume
            volume += diff.size * cell_volume
        return total / volume


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    rows = []
    for geometry in ('static', 'adaptive'):
        for physics in ('radiation', 'coupled'):
            root = args.root / f'dyn_{geometry}_{physics}'
            if not root.exists():
                continue
            files = sorted(root.glob('*.fields.*.athdf'))
            if files:
                initial = blocks(files[0])[2]
                final = blocks(files[-1])[2]
                rows.append(dict(test=f'{geometry}_{physics}_topology',
                                 a_blocks=initial['blocks'],
                                 a_fine_blocks=initial['fine_blocks'],
                                 b_blocks=final['blocks'],
                                 b_fine_blocks=final['fine_blocks']))
        a = args.root / f'dyn_static_radiation'
        b = args.root / f'dyn_adaptive_radiation'
        if geometry == 'adaptive' and a.exists() and b.exists():
            rows.append(dict(test='static_vs_adaptive_before_regrid',
                             **compare(output_at(a, 5), output_at(b, 5))))
    for geometry in ('static', 'adaptive'):
        root = args.root / f'restart_{geometry}'
        direct, resumed = root / 'direct', root / 'resumed'
        if output_at(direct) and output_at(resumed):
            rows.append(dict(test=f'restart_{geometry}',
                             **compare(output_at(direct), output_at(resumed))))
    current = args.root / 'restart_current_static'
    if output_at(current / 'direct') and output_at(current / 'resumed'):
        rows.append(dict(test='restart_current_static',
                         **compare(output_at(current / 'direct'),
                                   output_at(current / 'resumed'))))
    for geometry in ('static', 'adaptive'):
        current = args.root / f'coupled_current_{geometry}'
        guard = args.root / f'dyn_{geometry}_coupled'
        if output_at(current) and output_at(guard):
            row = dict(test=f'coupled_current_vs_guard_{geometry}',
                       **compare(output_at(current), output_at(guard)))
            row['radiation_L1'] = radiation_l1(output_at(current), output_at(guard))
            rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row})
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == '__main__':
    main()
