#!/usr/bin/env python3
"""Compare old source, fixed source and SEND-only reversal in original layout."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_wor119_full_time_series import metric, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--case', nargs=3, action='append', required=True,
                        metavar=('INDEX', 'FIXED_HDF', 'SEND_ONLY_HDF'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for index_text, fixed_path, send_path in args.case:
        index = int(index_text)
        tag = f'{index:05d}'
        paths = {
            'old_full': args.archive / 'fld/cases/n1024/output' /
                        f'shock_fld_n1024_full.prim_x_slice.{tag}.athdf',
            'RadEoS_N4096': args.archive / 'reference/cases/r4096/output' /
                            f'rad_eos_ref4096.prim_x_slice.{tag}.athdf',
            'fixed_full': Path(fixed_path),
            'send_only_full': Path(send_path),
        }
        data = {name: read(path) for name, path in paths.items()}
        ref = data['RadEoS_N4096']
        mask = (ref['x'] > .45) & (ref['x'] < .9)
        x_shock = float(ref['x'][mask][np.argmax(np.abs(np.gradient(
            ref['rho'][mask], ref['x'][mask])))] )
        window = [x_shock - .05, x_shock + .05]
        old, fixed, send = (data[name] for name in
                            ('old_full', 'fixed_full', 'send_only_full'))
        comparisons = {
            'old_vs_reference': metric(old, ref, window),
            'fixed_vs_reference': metric(fixed, ref, window),
            'send_only_vs_reference': metric(send, ref, window),
            'old_vs_fixed': metric(old, fixed, window),
            'send_only_vs_fixed': metric(send, fixed, window),
            'send_only_vs_old': metric(send, old, window),
        }
        old_fixed = comparisons['old_vs_fixed']['local_velocity_L1']
        results[tag] = {
            'window': window,
            'reference_shock_density_gradient_location': x_shock,
            'files': {name: {'path': str(item['path']), 'sha256': item['sha256'],
                             'time_code': float(item['time'])}
                      for name, item in data.items()},
            'comparisons': comparisons,
            'send_only_to_old_distance_divided_by_old_to_fixed_distance': (
                comparisons['send_only_vs_old']['local_velocity_L1'] / old_fixed
                if old_fixed else None),
        }
    ordered = sorted(results, key=int)
    times = [results[key]['files']['fixed_full']['time_code'] for key in ordered]
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.4), sharex=True,
                             constrained_layout=True)
    pairs = [
        ('old_vs_reference', 'old vs Rad EoS'),
        ('fixed_vs_reference', 'fixed vs Rad EoS'),
        ('send_only_vs_reference', 'SEND-only vs Rad EoS'),
        ('old_vs_fixed', 'old vs fixed'),
        ('send_only_vs_fixed', 'SEND-only vs fixed'),
        ('send_only_vs_old', 'SEND-only vs old'),
    ]
    for key, label in pairs:
        values = [results[tag]['comparisons'][key] for tag in ordered]
        axes[0].plot(times, [row['local_velocity_L1'] for row in values],
                     'o-', label=label)
        axes[1].plot(times,
                     [row['local_velocity_L1_after_density_phase_fit'] for row in values],
                     'o-', label=label)
    axes[0].set_ylabel('local velocity L1 (code units)')
    axes[1].set_ylabel('after density phase fit')
    axes[1].set_xlabel('time (code units)')
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend(fontsize=7, ncol=2)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / 'wor119_full_dependency.png', dpi=180)
    (args.out / 'wor119_full_dependency_results.json').write_text(
        json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
