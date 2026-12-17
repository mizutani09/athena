#!/usr/bin/env python3
"""Compare matching VL2 and RK2 pure-mode runs without altering raw data."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'wor214_narechania_20261211'
VL2_RUNS = Path('/home/kosuke/simulation/wor214_narechania_runs_20261211')
RK2_RUNS = Path('/home/kosuke/simulation/wor214_rk2_runs_20261217')


def key(row):
    return (row['case'], row['mode'], int(row['nx']),
            float(row['amplitude']), float(row['dt_cap']))


def numeric(row, field):
    return float(row[field]) if row[field] else ''


def final_errors(directory, row):
    name = (f"{row['case']}_{row['mode']}_n{row['nx']}_"
            f"a{float(row['amplitude']):g}_dt{float(row['dt_cap']):g}")
    run = directory / name
    setup = json.loads((run / 'setup.json').read_text())
    series = list(csv.DictReader((run / 'fourier_timeseries.csv').open()))
    t = float(series[-1]['time_code']) * setup['time_unit_s']
    s = complex(*setup['physical_eigenvalue_s'])
    amp = (float(series[-1]['mode_amplitude'])
           / float(series[0]['mode_amplitude']))
    phase = float(series[-1]['mode_phase_rad'])
    actual = amp * np.exp(1j * phase)
    expected = np.exp(s * t)
    return (setup['period_code'] / int(row['cycles']),
            abs(actual / expected - 1), abs(amp / abs(expected) - 1))


def main():
    with (BASE / 'wave_summary.csv').open() as f:
        vl2 = {key(r): r for r in csv.DictReader(f)}
    with (HERE / 'wave_summary.csv').open() as f:
        rk2 = {key(r): r for r in csv.DictReader(f)}
    if vl2.keys() != rk2.keys():
        missing_rk2 = sorted(vl2.keys() - rk2.keys())
        missing_vl2 = sorted(rk2.keys() - vl2.keys())
        raise RuntimeError(f'Unmatched runs: missing RK2={missing_rk2}, '
                           f'missing VL2={missing_vl2}')
    rows = []
    for k in sorted(rk2):
        a, b = vl2[k], rk2[k]
        dt_a, complex_a, amplitude_a = final_errors(VL2_RUNS, a)
        dt_b, complex_b, amplitude_b = final_errors(RK2_RUNS, b)
        rows.append(dict(
            case=b['case'], mode=b['mode'], nx=b['nx'],
            amplitude=b['amplitude'], dt_cap=b['dt_cap'],
            mean_dt_vl2_code=dt_a, mean_dt_rk2_code=dt_b,
            gamma_theory_s=b['gamma_theory_s'],
            gamma_vl2_s=a['gamma_fit_s'], gamma_rk2_s=b['gamma_fit_s'],
            gamma_relative_error_vl2=numeric(a, 'gamma_relative_error'),
            gamma_relative_error_rk2=numeric(b, 'gamma_relative_error'),
            phase_speed_relative_error_vl2=numeric(
                a, 'phase_speed_relative_error'),
            phase_speed_relative_error_rk2=numeric(
                b, 'phase_speed_relative_error'),
            final_complex_error_vl2=complex_a,
            final_complex_error_rk2=complex_b,
            final_amplitude_error_vl2=amplitude_a,
            final_amplitude_error_rk2=amplitude_b,
            initial_eigenvector_error_rk2=b['eigenvector_relative_error_initial'],
            final_eigenvector_error_rk2=b['eigenvector_relative_error_final'],
            mass_relative_drift_rk2=b['mass_relative_drift'],
            total_energy_relative_drift_rk2=b['total_energy_relative_drift'],
            max_divB_rk2=b['max_divB'],
            nonconverged_newton_rk2=b['nonconverged_newton'],
            max_fgmres_relative_residual_rk2=b['max_fgmres_relative_residual'],
        ))
    output = HERE / 'rk2_vl2_comparison.csv'
    with output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'Compared {len(rows)} matched runs: {output}')


if __name__ == '__main__':
    main()
