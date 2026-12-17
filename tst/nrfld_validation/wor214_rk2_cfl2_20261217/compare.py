#!/usr/bin/env python3
"""Compare standard-CFL RK2 to the CFL∝N^-1 series with N64 reuse."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'wor214_rk2_20261217'
OLD_RUNS = Path('/home/kosuke/simulation/wor214_rk2_runs_20261217')
NEW_RUNS = Path('/home/kosuke/simulation/wor214_rk2_cfl2_runs_20261217')
FIELDS = ('case', 'mode', 'nx', 'cfl_number', 'dt_cap', 'mean_dt_code',
          'gamma_theory_s', 'gamma_fit_s', 'gamma_relative_error',
          'phase_speed_relative_error', 'eigenvector_relative_error_initial',
          'eigenvector_relative_error_final', 'mass_relative_drift',
          'total_energy_relative_drift', 'max_divB', 'nonconverged_newton',
          'max_fgmres_relative_residual', 'source_series')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    old = read(OLD / 'wave_summary.csv')
    new = read(HERE / 'wave_summary.csv')
    rows = []
    for case in ('strong', 'weak'):
        for mode in ('fast', 'slow'):
            for nx in (64, 128, 256, 512):
                cap = .002 * 64 / nx
                a = [r for r in old if (r['case'], r['mode'], int(r['nx'])) ==
                     (case, mode, nx) and float(r['amplitude']) == 1e-5 and
                     abs(float(r['dt_cap'])-cap) < 1e-10]
                assert len(a) == 1, (case, mode, nx, len(a))
                sources = [('standard', a[0], .2)]
                if nx == 64:
                    sources.append(('reduced_reused', a[0], .2))
                else:
                    b = [r for r in new if (r['case'], r['mode'], int(r['nx'])) ==
                         (case, mode, nx) and float(r['amplitude']) == 1e-5]
                    assert len(b) == 1, (case, mode, nx, len(b))
                    sources.append(('reduced', b[0], .2*64/nx))
                for label, r, cfl in sources:
                    d = {k: r.get(k, '') for k in FIELDS}
                    old_name = f'{case}_{mode}_n{nx}_a1e-05_dt{cap:g}'
                    directory = (NEW_RUNS / f'{old_name}_cfl{cfl:g}'
                                 if label == 'reduced' else OLD_RUNS / old_name)
                    setup = json.loads((directory/'setup.json').read_text())
                    d.update(cfl_number=cfl, source_series=label,
                             mean_dt_code=setup['period_code']/int(r['cycles']))
                    rows.append(d)
    with (HERE/'cfl2_comparison.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    print('Wrote',len(rows),'rows to cfl2_comparison.csv')


if __name__ == '__main__':
    main()
