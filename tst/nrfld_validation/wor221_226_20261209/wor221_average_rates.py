#!/usr/bin/env python3
"""Summarize first frozen-Schur convergence from existing WOR-221 histories."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from wor221_analyze_full_history import analytic, final_profile, read_iterates


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def initial_discrete_error(case, reference, dt):
    data = read_iterates(case)[1]
    discrete = np.array([reference[round(float(x), 13)] for x in data[:, 6]])
    volume = data[:, 9]
    base = data[:, 10]
    contrast = analytic(data[:, 6], np.cbrt(volume), dt, 'be') - 1.0
    return float(np.sqrt(np.sum(volume * (base - discrete)**2)
                         / np.sum(volume * contrast**2)))


def crossing_iteration(rows, threshold):
    """First interpolated crossing, linear in iteration versus log10 residual."""
    before_k, before_log = 0., 0.
    goal = math.log10(threshold)
    for row in rows:
        after_k = float(row['iteration'])
        after_log = math.log10(float(row['true_residual_native']))
        if after_log <= goal:
            return before_k + (after_k-before_k)*(goal-before_log)/(after_log-before_log)
        before_k, before_log = after_k, after_log
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('history_csv', type=Path)
    parser.add_argument('raw_runs', type=Path)
    parser.add_argument('output_csv', type=Path)
    args = parser.parse_args()
    groups = {}
    with args.history_csv.open() as stream:
        for row in csv.DictReader(stream):
            key = (row['layout'], int(row['finest_n']), row['method'])
            groups.setdefault(key, []).append(row)
    result = []
    for (layout, n, method), rows in sorted(groups.items()):
        rows.sort(key=lambda row: int(row['iteration']))
        assert [int(r['iteration']) for r in rows] == list(range(1, len(rows) + 1))
        k = len(rows)
        last = rows[-1]
        dt = float(last['dt_code'])
        reference, ref_dt, spread = final_profile(
            args.raw_runs / f'gaussian_{layout}_n{n}' / 'reference')
        assert abs(dt - ref_dt) <= 1e-14 * max(1.0, dt) and spread < 1e-10
        initial_error = initial_discrete_error(
            args.raw_runs / f'gaussian_{layout}_n{n}' / method, reference, dt)
        final_error = float(last['error_discrete'])
        native_residual = float(last['true_residual_native'])
        volume_residual = float(last['true_residual_volume'])
        spatial_floor = float(last['discretization_floor'])
        first_below_floor = next(
            (int(r['iteration']) for r in rows
             if float(r['error_discrete']) <= spatial_floor), None)
        first_linear_target = next(
            (int(r['iteration']) for r in rows
             if float(r['true_residual_native']) <= 1e-10), None)
        first_error_1e8 = next(
            (r for r in rows if float(r['error_discrete']) <= 1e-8), None)
        common_k_1e2 = crossing_iteration(rows,1e-2)
        common_k_1e8 = crossing_iteration(rows,1e-8)
        common_slope = (-6.0/(common_k_1e8-common_k_1e2)
                        if common_k_1e2 is not None and common_k_1e8 is not None
                        else None)
        if first_error_1e8 is not None:
            safe_k = int(first_error_1e8['iteration'])
            safe_error = float(first_error_1e8['error_discrete'])
            safe_factor = (safe_error / initial_error)**(1 / safe_k)
        else:
            safe_k, safe_error, safe_factor = None, None, None
        result.append(dict(layout=layout, finest_n=n, method=method,
                           first_schur_iterations=k, dt_code=dt,
                           residual_norm='native unweighted true L2',
                           residual_start_iteration=0, residual_start=1.0,
                           residual_end_iteration=k, residual_end=native_residual,
                           residual_geometric_factor=native_residual**(1 / k),
                           mean_log10_residual_slope=math.log10(native_residual) / k,
                           common_residual_interval='1e-2 to 1e-8',
                           common_residual_start_iteration=common_k_1e2,
                           common_residual_end_iteration=common_k_1e8,
                           common_mean_log10_slope=common_slope,
                           common_geometric_factor=10**common_slope if common_slope is not None else None,
                           final_volume_weighted_residual=volume_residual,
                           discrete_error_norm='volume L2 / analytic BE contrast',
                           discrete_error_start_iteration=0,
                           discrete_error_start=initial_error,
                           discrete_error_end_iteration=k,
                           discrete_error_end=final_error,
                           discrete_error_geometric_factor=(final_error / initial_error)**(1 / k),
                           discrete_error_safe_end_iteration=safe_k,
                           discrete_error_safe_end=safe_error,
                           discrete_error_safe_geometric_factor=safe_factor,
                           spatial_discretization_floor=spatial_floor,
                           first_discrete_error_below_spatial_floor=first_below_floor,
                           first_native_residual_at_or_below_1e_minus_10=first_linear_target))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_csv, result)
    for r in result:
        print(r['layout'], r['finest_n'], r['method'],
              'residual factor', f"{r['residual_geometric_factor']:.4f}",
              'discrete error factor', f"{r['discrete_error_geometric_factor']:.4f}",
              'floor crossing', r['first_discrete_error_below_spatial_floor'],
              'linear stop', r['first_native_residual_at_or_below_1e_minus_10'])


if __name__ == '__main__':
    main()
