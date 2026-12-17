#!/usr/bin/env python3
"""Read-only error-order audit using saved WOR-214 Fourier series and linear matrix.

The split update below is a diagnostic surrogate, not the exact Athena++
discrete operator: H is integrated exactly and the thermal/diffusive block B
uses one backward-Euler step. No solver run or stored result is modified.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvals, expm

from narechania_reference import STATES, matrix, modes


HERE = Path(__file__).resolve().parent
RUNS = Path('/home/kosuke/simulation/wor214_narechania_runs_20261211')
CAPS = {64: .002, 128: .001, 256: .0005, 512: .00025}
ROWS = list(csv.DictReader((HERE / 'wave_summary.csv').open()))


def run(case, mode, n):
    cap = CAPS[n]
    row, = [r for r in ROWS if r['case'] == case and r['mode'] == mode
            and int(r['nx']) == n and float(r['amplitude']) == 1e-5
            and abs(float(r['dt_cap']) - cap) < 1e-10]
    directory = RUNS / f'{case}_{mode}_n{n}_a1e-05_dt{cap:g}'
    setup = json.loads((directory / 'setup.json').read_text())
    series = list(csv.DictReader((directory / 'fourier_timeseries.csv').open()))
    return row, setup, series


def order(values):
    return -np.polyfit(np.log2(list(CAPS)), np.log2(values), 1)[0]


def split_prediction(case, mode, n):
    """Finite-step eigensystem of (I-hB)^(-1) exp(hH)."""
    pressure, radiation = STATES[case]
    A = matrix(pressure, radiation)
    B = np.zeros_like(A)
    B[6:8, :] = A[6:8, :]
    B[6:8, 1] = 0  # gas compression and radiation work belong to H
    H = A - B
    _, roots, _, ids = modes(pressure, radiation)
    reference = roots[ids[mode]]
    row, setup, _ = run(case, mode, n)
    h = setup['period_code'] / int(row['cycles']) * setup['time_unit_s']
    M = np.linalg.solve(np.eye(8) - h * B, expm(h * H))
    roots_step = eigvals(M)
    root_step = roots_step[np.argmin(abs(roots_step - np.exp(h * reference)))]
    measured = np.log(root_step) / h
    return measured.real / reference.real - 1


def alfven_errors(n):
    row, setup, series = run('weak', 'alfven', n)
    amp = float(series[-1]['mode_amplitude']) / float(series[0]['mode_amplitude'])
    phase = float(series[-1]['mode_phase_rad'])
    periods = float(series[-1]['time_code']) / setup['period_code']
    expected = np.exp(-2j * np.pi * periods)
    complex_error = abs(amp * np.exp(1j * phase) - expected)
    amplitude_error = abs(amp - 1)
    phase_error = abs(phase + 2 * np.pi * periods) / (2 * np.pi * periods)

    # Smooth scalar MUSCL-Hancock characteristic model. Its coefficient is not
    # claimed to equal the VL2+HLLD+CT coefficient in Athena++.
    C = n / int(row['cycles'])
    theta = 2 * np.pi / n
    G = 1 - C * (1 - np.exp(-1j * theta)) * (
        1 + 0.5j * (1 - C) * np.sin(theta))
    scalar_amp_error = abs(abs(G) ** int(row['cycles']) - 1)
    scalar_phase_error = abs(np.angle(G) * int(row['cycles'])
                             + 2 * np.pi) / (2 * np.pi)
    return (complex_error, amplitude_error, phase_error,
            scalar_amp_error, scalar_phase_error)


def main():
    print('Magnetosonic damping-rate relative excess [%]:')
    for case, mode in [('strong', 'fast'), ('strong', 'slow'),
                       ('weak', 'fast'), ('weak', 'slow')]:
        observed = [float(run(case, mode, n)[0]['gamma_relative_error'])
                    for n in CAPS]
        model = [split_prediction(case, mode, n) for n in CAPS]
        print(f'  {case:6} {mode:4} observed=',
              ', '.join(f'{100*x:.4f}' for x in observed),
              f'  p={order(observed):.3f}')
        print('  split surrogate     =',
              ', '.join(f'{100*x:.4f}' for x in model))

    errors = np.array([alfven_errors(n) for n in CAPS])
    print('Alfven one-period errors, columns: complex, amplitude, phase/(2pi),'
          ' scalar amplitude, scalar phase/(2pi):')
    for n, values in zip(CAPS, errors):
        print(f'  N={n}:', ', '.join(f'{x:.9g}' for x in values))
    print('Alfven observed powers p: complex, amplitude, phase =',
          ', '.join(f'{order(errors[:, i]):.3f}' for i in range(3)))


if __name__ == '__main__':
    main()
