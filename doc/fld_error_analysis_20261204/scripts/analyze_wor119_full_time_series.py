#!/usr/bin/env python3
"""Track old versus frozen full-layout strong-shock residuals at saved times."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tst/nrfld_validation'))
from wor119_saved_shock_phase_audit_20261204 import profile  # noqa: E402


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    time, x, rho = profile(path, 'rho')
    _, _, velocity = profile(path, 'vel1')
    _, _, pressure = profile(path, 'press')
    return {'path': path, 'sha256': sha(path), 'time': time,
            'x': x, 'rho': rho, 'velocity': velocity, 'pressure': pressure}


def metric(current, reference, window):
    x = current['x']
    near = (x >= window[0]) & (x <= window[1])
    result = {}
    for name in ('rho', 'velocity', 'pressure'):
        ref = np.interp(x, reference['x'], reference[name])
        result[f'local_{name}_L1'] = float(np.mean(np.abs(current[name][near] - ref[near])))
        result[f'whole_{name}_relative_L1'] = float(np.mean(np.abs(current[name] - ref))
                                                  / np.mean(np.abs(ref)))
    fit = minimize_scalar(lambda shift: np.mean((
        current['rho'][near] - np.interp(
            x[near] - shift, reference['x'], reference['rho'])) ** 2),
        bounds=(-.01, .01), method='bounded', options={'xatol': 1e-8})
    shifted = np.interp(x - fit.x, reference['x'], reference['velocity'])
    result['density_phase_shift_code'] = float(fit.x)
    result['local_velocity_L1_after_density_phase_fit'] = float(np.mean(
        np.abs(current['velocity'][near] - shifted[near])))
    return result


def linear_time_adjust(current, previous, target_time, window):
    """Small same-grid time offset estimate from adjacent archived snapshots."""
    assert np.array_equal(current['x'], previous['x'])
    fraction = (target_time - current['time']) / (current['time'] - previous['time'])
    adjusted = {name: current[name] + fraction * (current[name] - previous[name])
                for name in ('rho', 'velocity', 'pressure')}
    adjusted.update({'x': current['x'], 'time': target_time})
    near = (current['x'] >= window[0]) & (current['x'] <= window[1])
    sizes = {f'local_{name}_L1_time_adjustment': float(np.mean(
        np.abs(adjusted[name][near] - current[name][near])))
        for name in ('rho', 'velocity', 'pressure')}
    sizes.update({'previous_path': str(previous['path']),
                  'previous_sha256': previous['sha256'],
                  'previous_time_code': float(previous['time']),
                  'linear_extrapolation_fraction': float(fraction)})
    return adjusted, sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--case', nargs=2, action='append', metavar=('INDEX', 'CANDIDATE_HDF'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for index_text, candidate_text in args.case:
        index = int(index_text)
        archive_index = f'{index:05d}'
        root = args.archive
        paths = {
            'old_full': root / 'fld/cases/n1024/output' /
                        f'shock_fld_n1024_full.prim_x_slice.{archive_index}.athdf',
            'RadEoS_N4096': root / 'reference/cases/r4096/output' /
                            f'rad_eos_ref4096.prim_x_slice.{archive_index}.athdf',
            'frozen_full': Path(candidate_text),
        }
        cases = {name: read(path) for name, path in paths.items()}
        ref, old, frozen = cases['RadEoS_N4096'], cases['old_full'], cases['frozen_full']
        mask = (ref['x'] > .45) & (ref['x'] < .9)
        x_shock = float(ref['x'][mask][np.argmax(np.abs(np.gradient(
            ref['rho'][mask], ref['x'][mask])))] )
        window = [x_shock - .05, x_shock + .05]
        results[archive_index] = {
            'reference_shock_density_gradient_location': x_shock,
            'local_window': window,
            'files': {name: {'path': str(item['path']), 'sha256': item['sha256'],
                             'time_code': float(item['time'])}
                      for name, item in cases.items()},
            'old_vs_reference': metric(old, ref, window),
            'frozen_vs_reference': metric(frozen, ref, window),
            'old_vs_frozen': metric(old, frozen, window),
            'old_minus_frozen_time_code': float(old['time'] - frozen['time']),
            'reference_minus_frozen_time_code': float(ref['time'] - frozen['time']),
        }
        if index > 0:
            previous_index = f'{index - 1:05d}'
            old_previous = read(root / 'fld/cases/n1024/output' /
                                f'shock_fld_n1024_full.prim_x_slice.{previous_index}.athdf')
            ref_previous = read(root / 'reference/cases/r4096/output' /
                                f'rad_eos_ref4096.prim_x_slice.{previous_index}.athdf')
            old_at_frozen_time, old_time_scale = linear_time_adjust(
                old, old_previous, frozen['time'], window)
            ref_at_frozen_time, ref_time_scale = linear_time_adjust(
                ref, ref_previous, frozen['time'], window)
            results[archive_index]['linear_time_offset_control'] = {
                'old': old_time_scale,
                'reference': ref_time_scale,
                'old_vs_frozen_local_velocity_L1': metric(
                    old_at_frozen_time, frozen, window)['local_velocity_L1'],
                'old_vs_reference_local_velocity_L1': metric(
                    old_at_frozen_time, ref_at_frozen_time, window)['local_velocity_L1'],
                'frozen_vs_reference_local_velocity_L1': metric(
                    frozen, ref_at_frozen_time, window)['local_velocity_L1'],
            }
        fig_profile, profile_axes = plt.subplots(2, 1, figsize=(8, 5.8),
                                                  sharex=True, constrained_layout=True)
        for name, item in [('Rad EoS N4096', ref), ('old full N1024', old),
                           ('fixed full N1024', frozen)]:
            profile_axes[0].plot(item['x'], item['velocity'], label=name)
        for name, item in [('old−Rad EoS', old), ('fixed−Rad EoS', frozen)]:
            reference_velocity = np.interp(item['x'], ref['x'], ref['velocity'])
            profile_axes[1].plot(item['x'], item['velocity'] - reference_velocity,
                                 label=name)
        for axis in profile_axes:
            axis.set_xlim(window[0] - .025, window[1] + .025)
            axis.axvspan(*window, color='gray', alpha=.1)
            axis.grid(alpha=.25)
            axis.legend(fontsize=8)
        profile_axes[0].set_ylabel('velocity (code units)')
        profile_axes[1].set_ylabel('velocity difference')
        profile_axes[1].set_xlabel('x (code lengths)')
        fig_profile.suptitle(f'Full-layout right shock at t≈{frozen["time"]:.3f}')
        args.out.mkdir(parents=True, exist_ok=True)
        fig_profile.savefig(args.out / f'wor119_full_profile_{archive_index}.png', dpi=180)
        plt.close(fig_profile)
    ordered = sorted(results, key=int)
    time = [results[key]['files']['frozen_full']['time_code'] for key in ordered]
    series = lambda section, measure: [results[key][section][measure] for key in ordered]
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True, constrained_layout=True)
    for section, label in [('old_vs_reference', 'old full vs Rad EoS'),
                           ('frozen_vs_reference', 'frozen full vs Rad EoS'),
                           ('old_vs_frozen', 'old full vs frozen full')]:
        axes[0].plot(time, series(section, 'local_velocity_L1'), 'o-', label=label)
        axes[1].plot(time, series(section, 'local_velocity_L1_after_density_phase_fit'),
                     'o-', label=label)
    axes[0].set_ylabel('local velocity L1 (code units)')
    axes[1].set_ylabel('after density phase fit')
    axes[1].set_xlabel('time (code units)')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / 'wor119_full_time_series.png', dpi=180)
    (args.out / 'wor119_full_time_series_results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
