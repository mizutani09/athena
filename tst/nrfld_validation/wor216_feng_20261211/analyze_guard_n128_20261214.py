#!/usr/bin/env python3
"""Compare N64/N128-root central-cube SMR against uniform N256 numerical data."""
import argparse
import csv
import math
from pathlib import Path

from analyze_central_cube_20261213 import metrics, uniform
from analyze_guard_highorder_20261214 import final_hdf, solver


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    refdir = args.root / 'u256_main_current'
    if not (refdir / 'status.txt').exists() or (refdir / 'status.txt').read_text().strip() != 'returncode=0':
        raise SystemExit('uniform 256 reference is not complete and valid')
    refpath = final_hdf(refdir)
    ref = uniform(refpath)
    rows = []
    for n in (64, 128):
        for mode in ('current', 'guard', 'cubic', 'direct', 'qifpi'):
            folder = args.root / (f'contrast_10_{mode}' if n == 64 and mode in ('current', 'guard', 'cubic')
                                  else f'stencil_10_{mode}' if n == 64 else f'n128_main_{mode}')
            if not (folder / 'status.txt').exists():
                continue
            status = (folder / 'status.txt').read_text().strip()
            if status != 'returncode=0':
                continue
            path = final_hdf(folder)
            row = dict(root_n=n, finest_n=2*n, mode=mode, status=status,
                       reference=str(refpath))
            row.update(metrics(path, ref))
            row.update(solver(folder))
            rows.append(row)
    for n in (64, 128):
        folder = args.root / f'reference_10_uniform{n}'
        if not (folder / 'status.txt').exists():
            continue
        path = final_hdf(folder)
        row = dict(root_n=n, finest_n=n, mode='uniform', status='returncode=0',
                   reference=str(refpath))
        row.update(metrics(path, ref))
        row.update(solver(folder))
        rows.append(row)
    for row in rows:
        if row['root_n'] != 128 or row['mode'] == 'uniform':
            continue
        coarse = next((x for x in rows if x['root_n']==64 and x['mode']==row['mode']), None)
        if coarse and row['L1'] > 0 and coarse['L1'] > 0:
            # The localized pulse barely touches the interface at high N;
            # this two-grid slope is NOT an asymptotic spatial order.
            row['two_grid_slope_not_spatial_order'] = math.log2(coarse['L1']/row['L1'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with args.output.open('w', newline='') as stream:
        w=csv.DictWriter(stream, keys, lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for row in rows:
        print(row['root_n'], row['mode'], row['L1'], row.get('two_grid_slope_not_spatial_order'),
              row['newton_iterations'], row['fgmres_iterations'])


if __name__ == '__main__':
    main()
