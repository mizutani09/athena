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
    assert len(values) >= 2 and values[-1, 0] >= 90009.9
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
    common = sorted(set.intersection(*(set(np.round(row['time'], 2)) for row in data.values())))
    time = np.array([t for t in common if 90000.1 <= t <= 90010.0])
    assert len(time) >= 90, (len(time), time[:3], time[-3:])
    top = {label: np.interp(time, row['time'], row['top_rad']) for label, row in data.items()}
    top_total = {label: np.interp(time, row['time'], row['top_total']) for label, row in data.items()}
    bottom_total = {label: np.interp(time, row['time'], row['bottom_total']) for label, row in data.items()}
    ratios = {
        '48_over_96_on': top['48_on'] / top['96_on'],
        '48_over_96_off': top['48_off'] / top['96_off'],
        'on_over_off_96': top['96_on'] / top['96_off'],
        'on_over_off_48': top['48_on'] / top['48_off'],
    }
    difference_in_differences = ((top['96_on'] - top['48_on'])
                                 - (top['96_off'] - top['48_off']))
    result = {
        'source_tree_note': 'one diagnostic solar binary shared by all four runs',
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
    }
    for label, row in data.items():
        values = top[label]
        result['cases'][label] = {
            'job': row['job'], 'history_sha256': row['history_sha256'],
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
