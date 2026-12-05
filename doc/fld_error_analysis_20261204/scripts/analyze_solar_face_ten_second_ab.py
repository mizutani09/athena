#!/usr/bin/env python3
"""Analyze four same-restart 10 s top-opacity reconstruction histories."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_run(root, grid, mode, job):
    run = root / f'solar_face_10s_{grid}_{mode}_{job}'
    name = f'solar_face_10s_{grid}_{mode}_{job}'
    path = run / 'out' / f'{name}.hst'
    values = np.atleast_2d(np.loadtxt(path))
    assert values.shape[1] >= 37
    assert np.all(np.diff(values[:, 0]) >= 0)
    log = (run / 'run.log').read_text()
    assert 'Terminating on time limit' in log
    valid = values[:, 0] >= 90000.1 - 1e-5
    values = values[valid]
    assert len(values) >= 90 and values[-1, 0] >= 90009.9
    return {
        'time': values[:, 0],
        'top_rad': values[:, 19],
        'top_total': values[:, 35],
        'bottom_total': values[:, 32] + values[:, 33] + values[:, 36],
        'job': job,
        'history_sha256': sha(path),
        'log_sha256': sha(run / 'run.log'),
        'input_manifest_sha256': sha(run / 'inputs.sha256'),
    }


def rounded_time_interpolate(row, time):
    """Alternative alignment after averaging duplicate printed timestamps."""
    unique, inverse = np.unique(row['time'], return_inverse=True)
    means = (np.bincount(inverse, weights=row['top_rad'])
             / np.bincount(inverse))
    return np.interp(time, unique, means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--job96on', required=True)
    parser.add_argument('--job96off', required=True)
    parser.add_argument('--job48on', required=True)
    parser.add_argument('--job48off', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    jobs = {'96_on': args.job96on, '96_off': args.job96off,
            '48_on': args.job48on, '48_off': args.job48off}
    data = {label: read_run(args.root, label[:2], label[3:], job)
            for label, job in jobs.items()}
    counts = {len(row['time']) for row in data.values()}
    assert len(counts) == 1, counts
    count = counts.pop()
    # Athena history uses six significant figures by default: around 90000 s,
    # 0.1-s output times round to one decimal and can repeat. The four runs
    # share the same output schedule, so pair by output ordinal instead.
    time = 90000.2 + .1 * np.arange(count)
    for row in data.values():
        assert np.max(np.abs(row['time'] - time)) <= .11
    top = {label: row['top_rad'] for label, row in data.items()}
    top_total = {label: row['top_total'] for label, row in data.items()}
    bottom_total = {label: row['bottom_total'] for label, row in data.items()}
    ratios = {
        '48_over_96_on': top['48_on'] / top['96_on'],
        '48_over_96_off': top['48_off'] / top['96_off'],
        'on_over_off_96': top['96_on'] / top['96_off'],
        'on_over_off_48': top['48_on'] / top['48_off'],
    }
    rounded_top = {label: rounded_time_interpolate(row, time)
                   for label, row in data.items()}
    rounded_ratios = {mode: rounded_top[f'48_{mode}'] / rounded_top[f'96_{mode}']
                      for mode in ('on', 'off')}
    difference_in_differences = ((top['96_on'] - top['48_on'])
                                 - (top['96_off'] - top['48_off']))
    result = {
        'source_tree_note': 'one diagnostic solar binary shared by all four runs',
        'time_alignment_note': ('Matched by 0.1-s history output ordinal; printed absolute '
                                'timestamps have only six significant figures and repeat.'),
        'matched_time_count': int(len(time)),
        'first_time_s': float(time[0]),
        'last_time_s': float(time[-1]),
        'cases': {},
        'ratios': {},
        'top_total_96_minus_48_on_mean_cgs': float(np.mean(top_total['96_on'] - top_total['48_on'])),
        'bottom_total_96_minus_48_on_mean_cgs': float(np.mean(bottom_total['96_on'] - bottom_total['48_on'])),
        'top_rad_difference_in_differences_mean_cgs': float(np.mean(difference_in_differences)),
        'top_rad_difference_in_differences_first_1s_mean_cgs': float(np.mean(
            difference_in_differences[time <= 90001.])),
        'top_rad_difference_in_differences_last_1s_mean_cgs': float(np.mean(
            difference_in_differences[time >= 90009.])),
        'top_rad_difference_in_differences_integrated_erg_cm2': float(np.trapezoid(
            difference_in_differences, time)),
        'rounded_timestamp_alignment_last_1s_ratio': {
            mode: float(np.mean(rounded_ratios[mode][time >= 90009.]))
            for mode in ('on', 'off')},
    }
    for label, row in data.items():
        values = top[label]
        result['cases'][label] = {
            'job': row['job'], 'history_sha256': row['history_sha256'],
            'reported_time_first_s': float(row['time'][0]),
            'reported_time_last_s': float(row['time'][-1]),
            'max_reported_time_minus_ordinal_s': float(np.max(np.abs(row['time'] - time))),
            'max_neighbor_top_rad_fractional_step': float(np.max(np.abs(np.diff(values)))
                                                       / np.mean(np.abs(values))),
            'last_1s_max_neighbor_top_rad_fractional_step': float(np.max(
                np.abs(np.diff(values[time >= 90009.])))
                / np.mean(np.abs(values[time >= 90009.]))),
            'log_sha256': row['log_sha256'],
            'input_manifest_sha256': row['input_manifest_sha256'],
            'top_rad_first_cgs': float(values[0]),
            'top_rad_last_cgs': float(values[-1]),
            'top_rad_mean_cgs': float(np.mean(values)),
            'top_rad_first_1s_mean_cgs': float(np.mean(values[time <= 90001.])),
            'top_rad_last_1s_mean_cgs': float(np.mean(values[time >= 90009.])),
            'top_total_mean_cgs': float(np.mean(top_total[label])),
            'bottom_total_mean_cgs': float(np.mean(bottom_total[label])),
            'top_rad_integrated_erg_cm2': float(np.trapezoid(values, time)),
            'top_total_minus_bottom_integrated_erg_cm2': float(np.trapezoid(
                top_total[label] - bottom_total[label], time)),
        }
    for label, values in ratios.items():
        result['ratios'][label] = {
            'first': float(values[0]), 'last': float(values[-1]),
            'mean': float(np.mean(values)),
            'first_1s_mean': float(np.mean(values[time <= 90001.])),
            'last_1s_mean': float(np.mean(values[time >= 90009.])),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'solar_face_ten_second_ab_results.json').write_text(json.dumps(result, indent=2) + '\n')
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, constrained_layout=True)
    for label, values in top.items():
        axes[0].plot(time - 90000., values / 1e10, label=label)
    for label in ('48_over_96_on', '48_over_96_off'):
        axes[1].plot(time - 90000., ratios[label], label=label)
    axes[2].plot(time - 90000., difference_in_differences / 1e10,
                 color='purple', label='on−off effect on 96−48 gap')
    axes[2].axhline(0., color='gray', lw=.8)
    axes[0].set_ylabel('top radiative flux (10¹⁰ erg cm⁻² s⁻¹)')
    axes[1].set_ylabel('48/96 top radiative flux')
    axes[2].set_ylabel('difference in differences (10¹⁰ cgs)')
    axes[2].set_xlabel('time after 90000 s (s)')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(args.out / 'solar_face_ten_second_ab.png', dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
