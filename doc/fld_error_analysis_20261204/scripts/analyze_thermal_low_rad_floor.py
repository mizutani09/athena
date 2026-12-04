#!/usr/bin/env python3
"""Measure the physical microkelvin control in a disposable lower-floor build."""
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
    p.add_argument('--grid', type=int, choices=(64,128), default=64)
    a = p.parse_args()
    grid = a.grid
    order = 7 if grid == 64 else 5
    configs = {
        'one_on': (f'thermal{grid}_lowtiny_one_floor_on', 1.),
        'one_off': (f'thermal{grid}_lowtiny_one_floor_off', 1.),
        'micro_on': (f'thermal{grid}_lowtiny_micro_floor_on', 1e-6),
        'micro_off': (f'thermal{grid}_lowtiny_micro_floor_off', 1e-6),
    }
    fields = {}; rows = {}
    for label, (prefix, ambient) in configs.items():
        run = a.audit / prefix
        p0 = run / 'out' / f'{prefix}.full3d.00000.athdf'
        p1 = run / 'out' / f'{prefix}.full3d.00001.athdf'
        ph = run / 'out' / f'{prefix}.hst'
        i, f = thermal_field(p0), thermal_field(p1)
        h = history(ph)
        ref = cell_mean_reference(p1, order, ambient)
        log = (run / 'run.log').read_text()
        fields[label] = (i, f, ref, ambient)
        front = shell_front(f['radius'], f['volume'], f['temperature'], f['dx'])[0]
        ref_front = shell_front(f['radius'], f['volume'], ref, f['dx'])[0]
        den = np.sum((ref-ambient)*f['volume'])
        rows[label] = {
            'initial_HDF_sha256': sha(p0), 'final_HDF_sha256': sha(p1),
            'history_sha256': sha(ph), 'input_sha256': sha(run / 'input.used'),
            'run_log_sha256': sha(run / 'run.log'),
            'newton_relaxed_accept_count': log.count('[NR] status=accepted_relaxed'),
            'newton_backtracking_failure_count': log.count('[NR] status=backtracking_exhausted'),
            'final_front_cm': float(front), 'reference_front_cm': float(ref_front),
            'matched_front_residual_cm': float(front-ref_front),
            'final_reference_contrast_L1': float(np.sum(abs(f['temperature']-ref)*f['volume'])/den),
            'relative_excess_energy_drift': float(h['all_E'][-1]/h['all_E'][0]-1),
            'initial_min_radiation_erg_cm3': float(np.min(i['radiation'])),
            'final_min_radiation_erg_cm3': float(np.min(f['radiation'])),
        }
    base_i, base_f, base_ref, _ = fields['one_on']
    vol = base_f['volume']; den = float(np.sum((base_ref-1.)*vol))
    l1 = lambda x: float(np.sum(np.abs(x)*vol)/den)
    for label,(i,f,_,_) in fields.items():
        assert np.array_equal(base_i['radius'],i['radius'])
        assert np.array_equal(vol,f['volume'])
    defaults = ({
        'one_on': 'thermal64_initial_cell_average',
        'one_off': 'thermal64_opacity_floor_zero',
        'micro_on': 'thermal64_ambient_microkelvin_relaxed',
        'micro_off': 'thermal64_ambient_microkelvin_floor_off',
    } if grid == 64 else {
        'one_on': 'thermal128_opacity_floor_on',
        'one_off': 'thermal128_opacity_floor_off_retry',
        'micro_on': 'thermal128_ambient_microkelvin_relaxed',
    })
    old_compare = {}
    for label, prefix in defaults.items():
        run = a.audit / prefix
        old0 = run / 'out' / f'{prefix}.full3d.00000.athdf'
        old1 = run / 'out' / f'{prefix}.full3d.00001.athdf'
        i, f = thermal_field(old0), thermal_field(old1)
        li, lf, _, _ = fields[label]
        old_compare[label] = {
            'default_initial_HDF_sha256': sha(old0), 'default_final_HDF_sha256': sha(old1),
            'initial_Tgas_identical': bool(np.array_equal(i['temperature'], li['temperature'])),
            'initial_Erad_identical': bool(np.array_equal(i['radiation'], li['radiation'])),
            'final_Tgas_identical': bool(np.array_equal(f['temperature'], lf['temperature'])),
            'final_Erad_identical': bool(np.array_equal(f['radiation'], lf['radiation'])),
            'final_Tgas_profile_difference_L1': l1(f['temperature']-lf['temperature']),
            'final_radiation_gas_equivalent_difference_L1': l1((f['radiation']-lf['radiation'])/.05),
        }
    one_floor = fields['one_off'][1]['temperature']-fields['one_on'][1]['temperature']
    micro_floor = fields['micro_off'][1]['temperature']-fields['micro_on'][1]['temperature']
    one_ambient = (fields['one_on'][1]['temperature']-1.)-(fields['micro_on'][1]['temperature']-1e-6)
    initial_ambient = (fields['one_on'][0]['temperature']-1.)-(fields['micro_on'][0]['temperature']-1e-6)
    result = {
        'source_src_tree': '746a47b858197419a21ad9662da3c6f3a92b5487',
        'diagnostic_binary_sha256': sha(a.audit/'thermal_low_rad_floor_src/bin/athena'),
        'diagnostic_TINY_NUMBER': 1e-40,
        'production_TINY_NUMBER': 1e-20,
        'grid': grid,
        'cell_average_reference_order': order,
        'runs': rows,
        'default_floor_build_comparison': old_compare,
        'one_K_floor_effect_L1': l1(one_floor),
        'microkelvin_floor_effect_L1': l1(micro_floor),
        'ambient_by_opacity_floor_interaction_L1': l1(micro_floor-one_floor),
        'initial_one_minus_micro_excess_contrast_L1': l1(initial_ambient),
        'final_one_minus_micro_excess_contrast_L1': l1(one_ambient),
        'evolution_only_one_minus_micro_excess_contrast_L1': l1(one_ambient-initial_ambient),
        'one_K_opacity_floor_front_shift_cm': rows['one_off']['final_front_cm']-rows['one_on']['final_front_cm'],
        'microkelvin_opacity_floor_front_shift_cm': rows['micro_off']['final_front_cm']-rows['micro_on']['final_front_cm'],
    }
    fig,ax=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    for label,(_,f,ref,ambient) in fields.items():
        _,r,profile=shell_front(f['radius'],vol,f['temperature']-ambient,f['dx'])
        _,_,ref_profile=shell_front(f['radius'],vol,ref-ambient,f['dx'])
        ax[0].plot(r,profile,label=label)
        ax[1].plot(r,profile-ref_profile,label=label)
    ax[0].set(ylabel='final shell temperature above ambient (K)')
    ax[1].set(xlabel='radius (cm)',ylabel='shell residual (K)')
    for item in ax:
        item.set_xlim(45,75);item.grid(alpha=.25);item.legend(fontsize=8)
    stem = 'thermal_low_rad_floor' if grid == 64 else 'thermal_low_rad_floor_n128'
    fig.savefig(a.out/f'{stem}.png',dpi=180)
    (a.out/f'{stem}_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
