#!/usr/bin/env python3
"""Audit the hard radiation floor behind the microkelvin Newton failure."""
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
from fld_error_audit_20261204 import history  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def attributes(line):
    return dict(re.findall(r'([A-Za-z_][A-Za-z_0-9]*)=([^ ]+)', line))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    labels = ['1e-9', '1e-10', '1e-11']
    rows = {}
    for label in labels:
        run = a.audit / f'thermal64_cold_newton_dt_{label}_floor_on'
        lines = (run / 'run.log').read_bytes().decode('utf-8', 'replace').splitlines()
        records = [attributes(line) for line in lines if line.startswith('[NR] status=') and
                   'dt_zero_initialization' not in line]
        assert records
        last = records[-1]
        rows[label] = {
            'exit_code': int((run / 'exit_code.txt').read_text().strip()),
            'newton_status': last['status'],
            'final_total_energy_max_norm': float(last['final_total_energy_max']),
            'final_total_energy_l2_norm': float(last['final_total_energy_l2']),
            'final_gas_max_norm': float(last['final_gas_max']),
            'fgmres_max_iterations': max(int(attributes(line)['iterations']) for line in lines
                                         if line.startswith('[LINEAR_FGMRES]')),
            'input_sha256': sha(run / 'input.used'),
            'log_sha256': sha(run / 'run.log'),
        }
    audit_log = a.audit / 'thermal_cold_defect_audit_run/run.log'
    audit_lines = audit_log.read_bytes().decode('utf-8', 'replace').splitlines()
    near_final = []
    for line in audit_lines:
        if not line.startswith('[NR_COLD_DEFECT]'):
            continue
        d = attributes(line)
        value = float(d['max_total_defect'])
        if 1e-6 < value < 1e-5:
            near_final.append((value, d))
    assert near_final
    value, d = max(near_final, key=lambda pair: pair[0])
    detail = {key: (int(d[key]) if key in ('rank', 'gid', 'cycle') else float(d[key]))
              for key in ('rank', 'gid', 'cycle', 'dt', 'max_total_defect',
                          'x', 'y', 'z', 'gas', 'gas_old', 'rad', 'rad_old',
                          'sigma_r', 'sigma_p')}
    c = 2.99792458e10
    floor = 1e-20
    ar = 7.5657e-15
    micro = 1e-6
    detail['radiation_floor_equivalent_temperature_K'] = (floor/ar)**.25
    detail['gas_delta_erg_cm3'] = detail['gas']-detail['gas_old']
    detail['expected_spurious_exchange_energy_erg_cm3'] = (
        detail['dt']*c*detail['sigma_p']*(floor-ar*micro**4))
    detail['predicted_normalized_total_defect'] = (
        detail['expected_spurious_exchange_energy_erg_cm3']/detail['gas_old'])
    result = {
        'source_src_tree': '746a47b858197419a21ad9662da3c6f3a92b5487',
        'source_thermal_diagnostic_binary_sha256': sha(a.audit/'thermal_init_average_src/bin/athena'),
        'cold_defect_audit_binary_sha256': sha(a.audit/'thermal_cold_defect_audit_src/bin/athena'),
        'cold_defect_audit_log_sha256': sha(audit_log),
        'dt_probes': rows,
        'worst_uniform_ambient_cell_after_iteration': detail,
        'hard_solver_radiation_floor_erg_cm3': floor,
        'problem_initializer_radiation_floor_erg_cm3': 1e-60,
        'microkelvin_equilibrium_radiation_energy_erg_cm3': ar*micro**4,
    }
    relaxed = a.audit / 'thermal64_ambient_microkelvin_relaxed'
    relaxed_log = (relaxed / 'run.log').read_text()
    nsteps = relaxed_log.count('[NR] status=accepted_relaxed')
    h = history(relaxed / 'out/thermal64_ambient_microkelvin_relaxed.hst')
    initial_energy = float(h['all_E'][0])
    observed_drift = float(h['all_E'][-1]/initial_energy-1)
    whole_box_prediction = nsteps * detail['expected_spurious_exchange_energy_erg_cm3'] * 400.**3 / initial_energy
    result['hard_floor_cumulative_energy_scale'] = {
        'relaxed_accept_count': nsteps,
        'initial_excess_total_energy_erg': initial_energy,
        'observed_relative_drift': observed_drift,
        'uniform_400cm_box_prediction_relative': whole_box_prediction,
        'observed_over_uniform_prediction': observed_drift/whole_box_prediction,
        'relaxed_history_sha256': sha(relaxed / 'out/thermal64_ambient_microkelvin_relaxed.hst'),
        'relaxed_run_log_sha256': sha(relaxed / 'run.log'),
    }
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    dts = np.array([float(s) for s in labels])
    vals = np.array([rows[s]['final_total_energy_max_norm'] for s in labels])
    ax.loglog(dts, vals, 'o-', label='measured maximum normalized defect')
    ax.loglog(dts, dts*detail['predicted_normalized_total_defect']/detail['dt'],
              '--', label='radiation-floor exchange / old gas energy')
    ax.axhline(1e-7, color='gray', lw=1, label='strict Newton threshold')
    ax.set(xlabel='time step (s)', ylabel='normalized total-energy defect')
    ax.grid(which='both', alpha=.25); ax.legend(fontsize=8)
    fig.savefig(a.out/'thermal_cold_newton_floor.png', dpi=180)
    (a.out/'thermal_cold_newton_floor_results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
