#!/usr/bin/env python3
"""Run B/C through difficult radiative shock and expansion cases."""
import csv
import os
import re
import subprocess
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('WOR239_STRESS_ROOT', str(HERE / 'stress_matrix_runs')))
RUNNER = HERE / 'run_shock_small.sh'

# All cases keep the physical radiation force and mixed-frame terms active.
CASES = [
    ('variable_streaming', dict(WOR239_NX1=256, WOR239_TLIM=.001,
        WOR239_CFL=.005, WOR239_OPACITY_R=.001, WOR239_OPACITY_P=1e-20,
        WOR239_ER_L=2, WOR239_ER_R=.5)),
    ('variable_transition', dict(WOR239_NX1=256, WOR239_TLIM=.001,
        WOR239_CFL=.005, WOR239_OPACITY_R=.01, WOR239_OPACITY_P=1e-20,
        WOR239_ER_L=2, WOR239_ER_R=.5)),
    ('variable_diffusive', dict(WOR239_NX1=256, WOR239_TLIM=.001,
        WOR239_CFL=.005, WOR239_OPACITY_R=.1, WOR239_OPACITY_P=1e-20,
        WOR239_ER_L=2, WOR239_ER_R=.5)),
    ('contrast_1000_variable', dict(WOR239_NX1=256, WOR239_TLIM=.0001,
        WOR239_CFL=.003, WOR239_RHO_R=1e-8, WOR239_OPACITY_R=.01,
        WOR239_OPACITY_P=1e-20, WOR239_ER_L=2, WOR239_ER_R=.5)),
    ('expansion_fixed', dict(WOR239_NX1=128, WOR239_TLIM=.0001,
        WOR239_CFL=.01, WOR239_VL=-1e8, WOR239_VR=1e8,
        WOR239_OPACITY_R=1e8, WOR239_OPACITY_P=1e-20,
        WOR239_ER_L=2, WOR239_ER_R=.5)),
    ('expansion_variable', dict(WOR239_NX1=128, WOR239_TLIM=.0001,
        WOR239_CFL=.01, WOR239_VL=-1e8, WOR239_VR=1e8,
        WOR239_OPACITY_R=.01, WOR239_OPACITY_P=1e-20,
        WOR239_ER_L=2, WOR239_ER_R=.5)),
    ('thermal_moderate', dict(WOR239_NX1=128, WOR239_TLIM=.001,
        WOR239_CFL=.005, WOR239_OPACITY_R=.01, WOR239_OPACITY_P=.1,
        WOR239_ER_L=2, WOR239_ER_R=.5)),
    ('thermal_stiff', dict(WOR239_NX1=128, WOR239_TLIM=.001,
        WOR239_CFL=.005, WOR239_OPACITY_R=.01, WOR239_OPACITY_P=1,
        WOR239_ER_L=2, WOR239_ER_R=.5)),
    ('near_streaming', dict(WOR239_NX1=128, WOR239_TLIM=.0001,
        WOR239_CFL=.003, WOR239_OPACITY_R=1e-5, WOR239_OPACITY_P=1e-20,
        WOR239_ER_L=2, WOR239_ER_R=.5)),
    ('thermal_LTE_moderate', dict(WOR239_NX1=128, WOR239_TLIM=.001,
        WOR239_CFL=.005, WOR239_OPACITY_R=.01, WOR239_OPACITY_P=.1)),
    ('thermal_LTE_stiff', dict(WOR239_NX1=128, WOR239_TLIM=.001,
        WOR239_CFL=.005, WOR239_OPACITY_R=.01, WOR239_OPACITY_P=1)),
    ('thermal_LTE_extreme', dict(WOR239_NX1=128, WOR239_TLIM=.001,
        WOR239_CFL=.005, WOR239_OPACITY_R=.01, WOR239_OPACITY_P=1e6)),
    ('thermal_LTE_small_dt', dict(WOR239_NX1=128, WOR239_TLIM=1e-5,
        WOR239_CFL=1e-4, WOR239_OPACITY_R=.01, WOR239_OPACITY_P=1)),
]


def metrics(case, mode, params, returncode):
    folder = ROOT / case / mode
    log = (folder / 'run.log').read_text() if (folder / 'run.log').exists() else ''
    success = 'Terminating on time limit' in log and 'FATAL ERROR' not in log
    nr = [int(x) for x in re.findall(r'\[NR\] status=(?:converged|accepted_backward_retry) iterations=(\d+)', log)]
    linear = [int(x) for x in re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+)', log)]
    counts = [tuple(map(int, x)) for x in re.findall(
        r'attempts=(\d+) invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)', log)]
    cycle_matches = re.findall(r'time=[\deE+.-]+ cycle=(\d+)', log)
    row = dict(case=case, mode=mode, nx1=params['WOR239_NX1'],
               tlim=params['WOR239_TLIM'], cfl=params['WOR239_CFL'],
               opacity_R=params['WOR239_OPACITY_R'],
               opacity_P=params['WOR239_OPACITY_P'],
               returncode=returncode, success=int(success),
               cycles=int(cycle_matches[-1]) if cycle_matches else -1,
               newton_max=max(nr) if nr else -1,
               linear_max=max(linear) if linear else -1,
               backward_retries=log.count('[NR_BACKWARD_RETRY]'),
               star_attempts=sum(x[0] for x in counts),
               star_fallbacks=sum(sum(x[1:]) for x in counts),
               min_rho='', min_pressure='', min_Er='', max_abs_velocity='',
               lambda_cell_min='', lambda_cell_max='')
    path = folder / f'wor239_shock_{mode}.prim_x_slice.00001.athdf'
    if success and path.exists():
        with h5py.File(path) as f:
            state = np.concatenate([f['prim'][:, b, 0, 0, 2:-2]
                                    for b in range(len(f['x1v']))], axis=1)
            x = np.concatenate(f['x1v'][:, 2:-2])
            order = np.argsort(x)
            x, state = x[order], state[:, order]
            assert np.isfinite(state).all()
            er = state[5]
            # Cell-centred diagnostic estimate, not the reconstructed face lambda.
            sigma = params['WOR239_OPACITY_R'] * 100.0
            ratio = np.abs(np.gradient(er, x)) / (sigma*er)
            lam = (2+ratio)/(6+3*ratio+ratio*ratio)
            row.update(min_rho=float(np.min(state[0])),
                       min_pressure=float(np.min(state[1])),
                       min_Er=float(np.min(er)),
                       max_abs_velocity=float(np.max(np.abs(state[2]))),
                       lambda_cell_min=float(np.min(lam)),
                       lambda_cell_max=float(np.max(lam)))
    return row


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for case, params in CASES:
        allowed = os.environ.get('WOR239_STRESS_CASES')
        if allowed and case not in allowed.split(','):
            continue
        for mode in 'BC':
            env = dict(os.environ, WOR239_MIXED='1', WOR239_MODES=mode,
                       WOR239_NLIM='1000',
                       **{key: str(value) for key, value in params.items()})
            folder = ROOT / case
            result = subprocess.run(['bash', str(RUNNER), str(folder)],
                                    env=env, cwd=HERE.parent.parent.parent,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True)
            row = metrics(case, mode, params, result.returncode)
            rows.append(row)
            print(case, mode, 'success', row['success'], 'cycles', row['cycles'],
                  'fallback', row['star_fallbacks'], flush=True)
            with (ROOT / 'matrix.csv').open('w', newline='') as out:
                writer = csv.DictWriter(out, rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)


if __name__ == '__main__':
    main()
