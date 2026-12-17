#!/usr/bin/env python3
"""Prepare RK2 magnetosonic inputs with CFL halved at each N doubling."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = Path('/home/kosuke/simulation/wor214_rk2_runs_20261217')
ROOT = Path('/home/kosuke/simulation/wor214_rk2_cfl2_runs_20261217')
REMOTE = '/work/mizutaniks/wor214_wave_rk2_cfl2_20261217'


def main():
    names = []
    for case in ('strong', 'weak'):
        for mode in ('fast', 'slow'):
            for nx in (128, 256, 512):
                cap = .002 * 64 / nx
                cfl = .2 * (64 / nx)
                old_name = f'{case}_{mode}_n{nx}_a1e-05_dt{cap:g}'
                name = f'{old_name}_cfl{cfl:g}'
                run = ROOT / name
                run.mkdir(parents=True, exist_ok=True)
                old_input = (OLD / old_name / 'input').read_text()
                assert old_input.count('cfl_number = 0.2') == 1
                assert old_input.count('integrator = rk2') == 1
                new_input = old_input.replace('cfl_number = 0.2', f'cfl_number = {cfl:.17g}')
                (run / 'input').write_text(new_input)
                setup = json.loads((OLD / old_name / 'setup.json').read_text())
                setup['cfl_number'] = cfl
                setup['parent_rk2_run'] = old_name
                (run / 'setup.json').write_text(json.dumps(setup, indent=2) + '\n')
                names.append(name)
    assert len(names) == 12
    (HERE / 'array_cases.txt').write_text('\n'.join(names[1:]) + '\n')
    (HERE / 'pilot_case.txt').write_text(names[0] + '\n')
    print(f'Prepared {len(names)} runs in {ROOT}; remote root {REMOTE}; pilot {names[0]}')


if __name__ == '__main__':
    main()
