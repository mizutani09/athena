#!/usr/bin/env python3
"""Copy a completed VL2 pure-mode input, changing only the integrator to RK2."""
import argparse
import json
from pathlib import Path

VL2_RUNS = Path('/home/kosuke/simulation/wor214_narechania_runs_20261211')
RUNS = Path('/home/kosuke/simulation/wor214_rk2_runs_20261217')
CAPS = {64: .002, 128: .001, 256: .0005, 512: .00025}


def prepare(case, mode, nx, amplitude=1e-5, dt_cap=None):
    cap = CAPS[nx] if dt_cap is None else dt_cap
    name = f'{case}_{mode}_n{nx}_a{amplitude:g}_dt{cap:g}'
    original_dir = VL2_RUNS / name
    directory = RUNS / name
    if not (original_dir / 'input').is_file():
        raise FileNotFoundError(original_dir / 'input')
    directory.mkdir(parents=True, exist_ok=True)
    input_file = directory / 'input'
    original = (original_dir / 'input').read_text()
    marker = 'integrator = vl2\n'
    assert original.count(marker) == 1
    input_file.write_text(original.replace(marker, 'integrator = rk2\n'))
    setup_file = directory / 'setup.json'
    setup = json.loads((original_dir / 'setup.json').read_text())
    setup['integrator'] = 'rk2'
    setup['reference_solver_commit'] = '54494e9ee31c8abf87e2a7b9429748516383dd5d'
    setup_file.write_text(json.dumps(setup, indent=2) + '\n')
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=('weak', 'strong'))
    parser.add_argument('mode', choices=('fast', 'slow', 'alfven'))
    parser.add_argument('nx', type=int, choices=CAPS)
    parser.add_argument('--amplitude', type=float, default=1e-5)
    parser.add_argument('--dt-cap', type=float)
    args = parser.parse_args()
    prepare(args.case, args.mode, args.nx, args.amplitude, args.dt_cap)
