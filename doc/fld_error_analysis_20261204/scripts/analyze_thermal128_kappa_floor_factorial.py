#!/usr/bin/env python3
"""Analyze matched N128 Planck-opacity by Rosseland-floor controls."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tst/nrfld_validation'))
from fld_error_audit_20261204 import A_RAD, history, shell_front, thermal_field  # noqa: E402
from analyze_thermal_ambient_ab import cell_mean_reference  # noqa: E402


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def shell_mean(radius, volume, value, width):
    index = np.floor(radius / width).astype(int)
    weight = np.bincount(index, weights=volume)
    center = np.bincount(index, weights=radius * volume) / np.maximum(weight, 1e-300)
    mean = np.bincount(index, weights=value * volume) / np.maximum(weight, 1e-300)
    good = weight > 0
    return center[good], mean[good]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    names = {
        f'{opacity}_{floor}': f'thermal128_lowtiny_one_floor_{floor}'
        + ('_kappa100' if opacity == 'kappa100' else '')
        for opacity in ('kappa1', 'kappa100') for floor in ('on', 'off')
    }
    fields, rows = {}, {}
    for label, name in names.items():
        run = args.audit / name
        initial_file = run / 'out' / f'{name}.full3d.00000.athdf'
        final_file = run / 'out' / f'{name}.full3d.00001.athdf'
        history_file = run / 'out' / f'{name}.hst'
        initial, final = thermal_field(initial_file), thermal_field(final_file)
        fields[label] = (initial, final)
        h = history(history_file)
        log = (run / 'run.log').read_text()
        linear = [(int(i), float(res)) for i, res in re.findall(
            r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)', log)]
        accepted = re.findall(r'\[NR\] status=(?:converged|accepted_backward_retry)[^\n]*', log)
        accepted_energy_max = [float(score) for line in accepted
                               for score in re.findall(r'final_total_energy_max=([0-9.eE+-]+)', line)]
        near = (final['temperature'] >= 5) & (final['temperature'] < 15)
        trad = (np.maximum(final['radiation'], 0) / A_RAD) ** .25
        rows[label] = {
            'initial_HDF_sha256': sha(initial_file),
            'final_HDF_sha256': sha(final_file),
            'input_sha256': sha(run / 'input.used'),
            'history_sha256': sha(history_file),
            'log_sha256': sha(run / 'run.log'),
            'front_cm': float(shell_front(final['radius'], final['volume'],
                                          final['temperature'], final['dx'])[0]),
            'near_front_abs_Tgas_Trad_p95_K': float(np.quantile(
                np.abs(final['temperature'][near] - trad[near]), .95)),
            'relative_excess_energy_drift': float(h['all_E'][-1] / h['all_E'][0] - 1),
            'backward_retry_accept_count': log.count('[NR] status=accepted_backward_retry'),
            'relaxed_accept_count': log.count('[NR] status=accepted_relaxed'),
            'FGMRES_call_count': len(linear),
            'FGMRES_max_iterations': max(i for i, _ in linear),
            'FGMRES_max_true_relative_residual': max(res for _, res in linear),
            'accepted_Newton_max_final_total_energy_score': max(accepted_energy_max),
            'time_s': float(final['time']),
        }
    base_initial, base_final = fields['kappa1_on']
    reference_file = args.audit / names['kappa1_on'] / 'out' / f"{names['kappa1_on']}.full3d.00001.athdf"
    reference = cell_mean_reference(reference_file, 5, 1.)
    volume = base_final['volume']
    denominator = float(np.sum((reference - 1.) * volume))
    l1 = lambda delta: float(np.sum(np.abs(delta) * volume) / denominator)
    for label, (initial, final) in fields.items():
        assert np.array_equal(base_initial['temperature'], initial['temperature'])
        assert np.array_equal(base_initial['radiation'], initial['radiation'])
        assert np.array_equal(base_final['volume'], final['volume'])
        rows[label]['reference_contrast_L1'] = l1(final['temperature'] - reference)
    temp = {label: item[1]['temperature'] for label, item in fields.items()}
    high_on = temp['kappa100_on'] - temp['kappa1_on']
    high_off = temp['kappa100_off'] - temp['kappa1_off']
    floor_base = temp['kappa1_off'] - temp['kappa1_on']
    floor_high = temp['kappa100_off'] - temp['kappa100_on']
    result = {
        'source_tree': '746a47b858197419a21ad9662da3c6f3a92b5487',
        'binary_sha256': sha(args.audit / 'thermal_low_rad_floor_src/bin/athena'),
        'reference_order': 5,
        'runs': rows,
        'kappa100_minus_kappa1_L1_floor_on': l1(high_on),
        'kappa100_minus_kappa1_L1_floor_off': l1(high_off),
        'floor_off_minus_on_L1_kappa1': l1(floor_base),
        'floor_off_minus_on_L1_kappa100': l1(floor_high),
        'kappa_by_floor_interaction_L1': l1(high_off - high_on),
        'kappa100_minus_kappa1_front_shift_floor_on_cm': rows['kappa100_on']['front_cm'] - rows['kappa1_on']['front_cm'],
        'kappa100_minus_kappa1_front_shift_floor_off_cm': rows['kappa100_off']['front_cm'] - rows['kappa1_off']['front_cm'],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'thermal128_kappa_floor_factorial_results.json').write_text(json.dumps(result, indent=2) + '\n')
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    radius, width = base_final['radius'], base_final['dx']
    for label, value in [('floor on', high_on), ('floor off', high_off)]:
        r, mean = shell_mean(radius, volume, value, width)
        axes[0].plot(r, mean, label=label)
    for label, value in [('kappa1', floor_base), ('kappa100', floor_high)]:
        r, mean = shell_mean(radius, volume, value, width)
        axes[1].plot(r, mean, label=label)
    axes[0].set_ylabel('Tgas change from kappaP ×100 (K)')
    axes[1].set_ylabel('Tgas change from removing Rosseland floor (K)')
    axes[1].set_xlabel('radius (cm)')
    for ax in axes:
        ax.set_xlim(45, 75)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(args.out / 'thermal128_kappa_floor_factorial.png', dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
