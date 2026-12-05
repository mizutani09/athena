#!/usr/bin/env python3
"""Compare early and selected-state 48 km same-restart opacity on/off histories."""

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


def read(path, base):
    data = np.atleast_2d(np.loadtxt(path))
    assert data.shape[1] >= 37
    first_saved = {'time_s': float(data[0, 0]),
                   'top_rad_cgs': float(data[0, 19])}
    # Keep the common nominal 0.2–10.0 s schedule. Printed absolute times
    # have six significant figures and can repeat, so compare by row ordinal.
    data = data[data[:, 0] >= base + .2 - 1e-5]
    assert len(data) == 99, (path, len(data))
    nominal = .2 + .1 * np.arange(99)
    assert np.max(np.abs(data[:, 0] - base - nominal)) <= .11
    return {'time': nominal, 'top_rad': data[:, 19], 'top_total': data[:, 35],
            'bottom_total': data[:, 32] + data[:, 33] + data[:, 36],
            'history_sha256': sha(path), 'path': str(path),
            'first_saved': first_saved}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('early_on', 'early_off', 'late_on', 'late_off'):
        parser.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    paths = {name: getattr(args, name) for name in
             ('early_on', 'early_off', 'late_on', 'late_off')}
    rows = {name: read(path, 90000 if name.startswith('early') else 97000)
            for name, path in paths.items()}
    time = rows['early_on']['time']
    result = {'time_alignment': 'common 0.2–10.0 s history output ordinal',
              'sample_count': len(time), 'cases': {}, 'pairs': {}}
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                             constrained_layout=True)
    for name, row in rows.items():
        result['cases'][name] = {
            'history_sha256': row['history_sha256'], 'history_path': row['path'],
            'first_saved': row['first_saved'],
            'top_rad_first_cgs': float(row['top_rad'][0]),
            'top_rad_last_cgs': float(row['top_rad'][-1]),
            'top_rad_mean_cgs': float(np.mean(row['top_rad'])),
            'top_rad_last_1s_mean_cgs': float(np.mean(row['top_rad'][time >= 9.])),
            'top_total_last_1s_mean_cgs': float(np.mean(row['top_total'][time >= 9.])),
            'bottom_total_last_1s_mean_cgs': float(np.mean(row['bottom_total'][time >= 9.])),
        }
        axes[0].plot(time, row['top_rad'] / 1e10, label=name)
    for phase in ('early', 'late'):
        on, off = rows[phase + '_on'], rows[phase + '_off']
        ratio = on['top_rad'] / off['top_rad']
        difference = on['top_rad'] - off['top_rad']
        result['pairs'][phase] = {
            'first_saved_time_s': on['first_saved']['time_s'],
            'on_over_off_first_saved': float(
                on['first_saved']['top_rad_cgs'] / off['first_saved']['top_rad_cgs']),
            'on_over_off_first': float(ratio[0]),
            'on_over_off_at_1s': float(ratio[8]),
            'on_over_off_at_2s': float(ratio[18]),
            'on_over_off_at_5s': float(ratio[48]),
            'on_over_off_at_10s': float(ratio[-1]),
            'on_over_off_mean': float(np.mean(ratio)),
            'on_over_off_last_1s_mean': float(np.mean(ratio[time >= 9.])),
            'on_minus_off_flux_mean_cgs': float(np.mean(difference)),
            'on_minus_off_flux_last_1s_mean_cgs': float(np.mean(difference[time >= 9.])),
            'on_minus_off_top_total_last_1s_mean_cgs': float(np.mean(
                (on['top_total'] - off['top_total'])[time >= 9.])),
            'on_minus_off_bottom_total_last_1s_mean_cgs': float(np.mean(
                (on['bottom_total'] - off['bottom_total'])[time >= 9.])),
        }
        axes[1].plot(time, 100 * (ratio - 1), label=phase)
    result['late_minus_early_boost_last_1s_percentage_points'] = 100 * (
        result['pairs']['late']['on_over_off_last_1s_mean']
        - result['pairs']['early']['on_over_off_last_1s_mean'])
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('top radiative flux (10¹⁰ erg cm⁻² s⁻¹)')
    axes[1].set_ylabel('reconstruction flux boost (%)')
    axes[1].set_xlabel('time since each 48 km restart (s)')
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / 'solar_late48_ten_second_ab.png', dpi=180)
    (args.out / 'solar_late48_ten_second_ab_results.json').write_text(
        json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
