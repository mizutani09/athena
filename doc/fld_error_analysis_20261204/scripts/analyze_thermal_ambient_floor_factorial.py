#!/usr/bin/env python3
"""Measure the N64 ambient-temperature by Rosseland-opacity-floor interaction."""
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
from analyze_thermal_ambient_ab import cell_mean_reference  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    configs = {
        'one_floor': ('thermal64_initial_cell_average', 'thermal64_initial_cell_average', 1.),
        'one_zero': ('thermal64_opacity_floor_zero', 'thermal64_opacity_floor_zero', 1.),
        'micro_floor': ('thermal64_ambient_microkelvin_relaxed', 'thermal64_ambient_microkelvin_relaxed', 1e-6),
        'micro_zero': ('thermal64_ambient_microkelvin_floor_off', 'thermal64_ambient_microkelvin_floor_off', 1e-6),
    }
    fields = {}; rows = {}
    for label, (dirname, prefix, ambient) in configs.items():
        run = a.audit / dirname
        p0 = run / 'out' / f'{prefix}.full3d.00000.athdf'
        p1 = run / 'out' / f'{prefix}.full3d.00001.athdf'
        ph = run / 'out' / f'{prefix}.hst'
        i, f = thermal_field(p0), thermal_field(p1)
        h = history(ph)
        ref = cell_mean_reference(p1, 7, ambient)
        assert np.array_equal(i['radius'], f['radius'])
        fields[label] = (i, f, ambient, ref)
        front = shell_front(f['radius'], f['volume'], f['temperature'], f['dx'])[0]
        ref_front = shell_front(f['radius'], f['volume'], ref, f['dx'])[0]
        den = np.sum((ref - ambient) * f['volume'])
        rows[label] = {
            'initial_HDF_sha256': sha(p0), 'final_HDF_sha256': sha(p1),
            'history_sha256': sha(ph), 'input_sha256': sha(run / 'input.used'),
            'run_log_sha256': sha(run / 'run.log'),
            'final_front_cm': float(front),
            'reference_front_cm': float(ref_front),
            'matched_front_residual_cm': float(front-ref_front),
            'final_reference_contrast_L1': float(np.sum(np.abs(f['temperature']-ref)*f['volume'])/den),
            'relative_excess_energy_drift': float(h['all_E'][-1]/h['all_E'][0]-1),
        }
    vol = fields['one_floor'][1]['volume']
    den = np.sum((fields['one_floor'][3] - 1.)*vol)
    for label, (i, f, _, _) in fields.items():
        assert np.array_equal(vol, f['volume'])
    l1 = lambda x: float(np.sum(np.abs(x)*vol)/den)
    floor_one = fields['one_zero'][1]['temperature'] - fields['one_floor'][1]['temperature']
    floor_micro = fields['micro_zero'][1]['temperature'] - fields['micro_floor'][1]['temperature']
    interaction = floor_micro - floor_one
    result = {
        'runs': rows,
        'one_K_floor_effect_L1': l1(floor_one),
        'microkelvin_floor_effect_L1': l1(floor_micro),
        'ambient_by_floor_interaction_L1': l1(interaction),
        'ambient_by_floor_interaction_max_abs_K': float(np.max(np.abs(interaction))),
        'ambient_by_floor_interaction_signed_integral_K_cm3': float(np.sum(interaction*vol)),
        'one_K_floor_front_shift_cm': rows['one_zero']['final_front_cm'] - rows['one_floor']['final_front_cm'],
        'microkelvin_floor_front_shift_cm': rows['micro_zero']['final_front_cm'] - rows['micro_floor']['final_front_cm'],
        'front_shift_interaction_cm': (rows['micro_zero']['final_front_cm']-rows['micro_floor']['final_front_cm'])
                                      -(rows['one_zero']['final_front_cm']-rows['one_floor']['final_front_cm']),
        'initial_fields_identical_within_each_ambient': {
            ambient: bool(np.array_equal(fields[f'{ambient}_floor'][0]['temperature'],
                                         fields[f'{ambient}_zero'][0]['temperature']) and
                          np.array_equal(fields[f'{ambient}_floor'][0]['radiation'],
                                         fields[f'{ambient}_zero'][0]['radiation']))
            for ambient in ('one', 'micro')},
    }
    control = a.audit / 'thermal64_opacity_floor_off_relaxed'
    cp0 = control / 'out/thermal64_opacity_floor_off_relaxed.full3d.00000.athdf'
    cp1 = control / 'out/thermal64_opacity_floor_off_relaxed.full3d.00001.athdf'
    ci, cf = thermal_field(cp0), thermal_field(cp1)
    strict_i, strict_f, _, _ = fields['one_zero']
    result['one_K_floor_off_relaxed_gate_control'] = {
        'initial_HDF_sha256': sha(cp0), 'final_HDF_sha256': sha(cp1),
        'input_sha256': sha(control / 'input.used'),
        'run_log_sha256': sha(control / 'run.log'),
        'initial_Tgas_identical': bool(np.array_equal(ci['temperature'], strict_i['temperature'])),
        'initial_Erad_identical': bool(np.array_equal(ci['radiation'], strict_i['radiation'])),
        'final_Tgas_identical': bool(np.array_equal(cf['temperature'], strict_f['temperature'])),
        'final_Erad_identical': bool(np.array_equal(cf['radiation'], strict_f['radiation'])),
    }
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    for label, (_, f, ambient, ref) in fields.items():
        _, r, profile = shell_front(f['radius'], vol, f['temperature']-ambient, f['dx'])
        _, _, reference = shell_front(f['radius'], vol, ref-ambient, f['dx'])
        ax[0].plot(r, profile, label=label)
        ax[1].plot(r, profile-reference, label=label)
    ax[0].set(ylabel='final shell temperature above ambient (K)')
    ax[1].set(xlabel='radius (cm)', ylabel='shell residual (K)')
    for item in ax:
        item.set_xlim(45, 75); item.grid(alpha=.25); item.legend(fontsize=8)
    fig.savefig(a.out / 'thermal_ambient_floor_factorial.png', dpi=180)
    (a.out / 'thermal_ambient_floor_factorial_results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
