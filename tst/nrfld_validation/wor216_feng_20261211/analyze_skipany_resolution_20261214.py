#!/usr/bin/env python3
"""Measure bias from the first-cycle guard-mask cache ablation; diagnostic only."""
import argparse
import csv
from pathlib import Path

from analyze_central_cube_20261213 import metrics, uniform
from analyze_guard_highorder_20261214 import final_hdf, solver
from analyze_guard_topology_restart_20261214 import compare, radiation_l1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    reference = uniform(final_hdf(args.root / 'u256_main_current'))
    old_reference = uniform(final_hdf(args.root / 'reference_10_uniform128'))
    rows = []
    for n in (64, 128):
        original = args.root / ('contrast_10_guard' if n == 64 else 'n128_main_guard')
        corrected = args.root / f'n{n}_guard_skipany_pdebug'
        if not (corrected / 'status.txt').exists():
            continue
        status = (corrected / 'status.txt').read_text().strip()
        if status != 'returncode=0':
            rows.append(dict(root_n=n, status=status))
            continue
        orig_hdf, ablated_hdf = final_hdf(original), final_hdf(corrected)
        matched = compare(orig_hdf, ablated_hdf)
        row = dict(root_n=n, status=status,
                   final_field_max_abs_difference=matched['max_abs'],
                   final_Er_L1_difference=radiation_l1(orig_hdf, ablated_hdf))
        row.update({f'ablated_{k}': v for k, v in solver(corrected).items()})
        row.update({f'original_{k}': v for k, v in solver(original).items()})
        for label, mesh in [('uniform256', reference),
                            ('same_finest_uniform128', old_reference if n == 64 else reference)]:
            row.update({f'ablated_{label}_{k}': v for k, v in metrics(ablated_hdf, mesh).items()})
            row.update({f'original_{label}_{k}': v for k, v in metrics(orig_hdf, mesh).items()})
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with args.output.open('w', newline='') as file:
        writer = csv.DictWriter(file, keys, lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    for row in rows:
        print(row['root_n'], row['status'], 'field_L1', row.get('final_Er_L1_difference'),
              'original_L1', row.get('original_uniform256_L1'),
              'ablated_L1', row.get('ablated_uniform256_L1'),
              'fgmres', row.get('original_fgmres_iterations'),
              row.get('ablated_fgmres_iterations'))


if __name__ == '__main__':
    main()
