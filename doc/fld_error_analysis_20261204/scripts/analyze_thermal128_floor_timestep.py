#!/usr/bin/env python3
"""Resolve N128 Rosseland floor by time-step interaction on matched initial fields."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tst/nrfld_validation'))
from fld_error_audit_20261204 import history, shell_front, thermal_field  # noqa: E402
from analyze_thermal_cell_average import cell_average_reference  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    configs = {
        'nominal': {'on': 'thermal128_opacity_floor_on',
                    'off': 'thermal128_opacity_floor_off_retry'},
        'half': {'on': 'thermal128_opacity_floor_on_dt_half',
                 'off': 'thermal128_opacity_floor_off_dt_half'},
        'quarter': {'on': 'thermal128_opacity_floor_on_dt_quarter',
                    'off': 'thermal128_opacity_floor_off_dt_quarter'},
    }
    fields, rows = {}, {}
    for dt_mode, floor_modes in configs.items():
        rows[dt_mode] = {}
        for floor_mode, prefix in floor_modes.items():
            run = a.audit / prefix
            p0 = run / 'out' / f'{prefix}.full3d.00000.athdf'
            p1 = run / 'out' / f'{prefix}.full3d.00001.athdf'
            ph = run / 'out' / f'{prefix}.hst'
            initial, final = thermal_field(p0), thermal_field(p1)
            h = history(ph)
            fields[(dt_mode, floor_mode)] = (initial, final)
            front = shell_front(final['radius'], final['volume'], final['temperature'], final['dx'])[0]
            rows[dt_mode][floor_mode] = {
                'initial_HDF_sha256': sha(p0), 'final_HDF_sha256': sha(p1),
                'history_sha256': sha(ph), 'input_sha256': sha(run / 'input.used'),
                'run_log_sha256': sha(run / 'run.log'),
                'front_cm': float(front),
                'relative_excess_energy_drift': float(h['all_E'][-1]/h['all_E'][0]-1),
            }
    base_i, base_f = fields[('nominal', 'on')]
    vol = base_f['volume']; radius = base_f['radius']; dx = base_f['dx']
    ref = cell_average_reference(a.audit / configs['nominal']['on'] / 'out' /
                                 (configs['nominal']['on']+'.full3d.00001.athdf'), 5)
    den = float(np.sum((ref-1.)*vol))
    l1 = lambda x: float(np.sum(np.abs(x)*vol)/den)
    zero_dt = {}
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    for dt_mode in configs:
        on_i, on_f = fields[(dt_mode, 'on')]
        off_i, off_f = fields[(dt_mode, 'off')]
        assert np.array_equal(base_i['temperature'], on_i['temperature'])
        assert np.array_equal(base_i['radiation'], on_i['radiation'])
        assert np.array_equal(on_i['temperature'], off_i['temperature'])
        assert np.array_equal(on_i['radiation'], off_i['radiation'])
        assert np.array_equal(vol, off_f['volume'])
        on = on_f['temperature']; off = off_f['temperature']
        pair = off-on
        rows[dt_mode]['pair'] = {
            'floor_off_minus_on_profile_L1': l1(pair),
            'floor_off_minus_on_front_cm': rows[dt_mode]['off']['front_cm']-rows[dt_mode]['on']['front_cm'],
            'on_reference_L1': l1(on-ref), 'off_reference_L1': l1(off-ref),
        }
        _, r, p_on = shell_front(radius, vol, on, dx)
        _, _, p_off = shell_front(radius, vol, off, dx)
        ax[0].plot(r, p_off-p_on, label=dt_mode)
        ax[1].plot(r, p_on, label='floor on '+dt_mode)
        ax[1].plot(r, p_off, '--', label='floor off '+dt_mode)
    for floor_mode in ('on', 'off'):
        _, nominal = fields[('nominal', floor_mode)]
        _, half = fields[('half', floor_mode)]
        _, quarter = fields[('quarter', floor_mode)]
        f1 = rows['nominal'][floor_mode]['front_cm']
        f2 = rows['half'][floor_mode]['front_cm']
        f4 = rows['quarter'][floor_mode]['front_cm']
        zero_dt[floor_mode] = {
            'nominal_minus_half_profile_L1': l1(nominal['temperature']-half['temperature']),
            'half_minus_quarter_profile_L1': l1(half['temperature']-quarter['temperature']),
            'nominal_minus_half_front_cm': f1-f2,
            'half_minus_quarter_front_cm': f2-f4,
            'linear_zero_dt_front_from_half_quarter_cm': 2*f4-f2,
            'linear_zero_dt_profile_from_half_quarter_reference_L1':
                l1(2*quarter['temperature']-half['temperature']-ref),
        }
    result = {
        'source_src_tree': '746a47b858197419a21ad9662da3c6f3a92b5487',
        'cell_average_reference_order': 5,
        'runs_and_pairs': rows,
        'time_convergence': zero_dt,
        'extrapolated_floor_front_effect_cm':
            zero_dt['off']['linear_zero_dt_front_from_half_quarter_cm']-
            zero_dt['on']['linear_zero_dt_front_from_half_quarter_cm'],
    }
    ax[0].set(ylabel='floor off − on shell temperature (K)')
    ax[1].set(xlabel='radius (cm)', ylabel='shell temperature (K)')
    for item in ax:
        item.set_xlim(48, 70); item.grid(alpha=.25); item.legend(fontsize=7)
    fig.savefig(a.out / 'thermal128_floor_timestep.png', dpi=180)
    (a.out / 'thermal128_floor_timestep_results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
