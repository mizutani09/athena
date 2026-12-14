#!/usr/bin/env python3
"""Analyze the 224-rank N128 guard ablation on the same MPI rank count."""
import argparse
import csv
from pathlib import Path

from analyze_central_cube_20261213 import uniform, metrics
from analyze_guard_highorder_20261214 import final_hdf, solver
from analyze_guard_topology_restart_20261214 import compare, radiation_l1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    target = a.root / 'n128_guard_skipany_matched'
    if (target / 'status.txt').read_text().strip() != 'returncode=0':
        raise SystemExit('224-rank diagnostic did not complete successfully')
    h = final_hdf(target)
    ref = uniform(final_hdf(a.root / 'u256_main_current'))
    row = {'root_n': 128, 'ranks': 224, 'status': 'returncode=0'}
    row.update(metrics(h, ref))
    row.update(solver(target))
    for name, folder in [('original_guard', a.root/'n128_main_guard'),
                         ('skipany_112', a.root/'n128_guard_skipany_pdebug')]:
        other = final_hdf(folder)
        row[f'{name}_max_field_diff'] = compare(h, other)['max_abs']
        row[f'{name}_Er_L1_diff'] = radiation_l1(h, other)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as file:
        w = csv.DictWriter(file, sorted(row), lineterminator='\n')
        w.writeheader(); w.writerow(row)
    for key in ('L1','L2','Linf','fgmres_iterations','original_guard_Er_L1_diff',
                'skipany_112_Er_L1_diff'):
        print(key, row[key])


if __name__ == '__main__':
    main()
