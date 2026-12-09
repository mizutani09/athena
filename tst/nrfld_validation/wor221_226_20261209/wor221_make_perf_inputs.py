#!/usr/bin/env python3
"""Make identical two-step, first-step-warmup restart-sweep inputs."""
from pathlib import Path
import re

ROOT = Path(__file__).parent
OUT = ROOT / 'wor221_restart_inputs'
CASES = {
    'uniform': (OUT / 'gaussian_uniform_n128.input', 0.015635816962413378),
    'amr': (OUT / 'gaussian_amr_n128.input', 0.015635816962413378),
    'varcoeff': (ROOT / 'wor221_varcoeff_stress.input', 3e-7),
}


def set_key(s, key, value):
    s, count = re.subn(rf'(?m)^({re.escape(key)}\s*=\s*)[^\n#]+',
                       lambda m: m.group(1) + str(value), s)
    if count != 1:
        raise AssertionError((key, count))
    return s


def main():
    for name, (source, dt) in CASES.items():
        s = source.read_text()
        s = set_key(s, 'nlim', 2)
        s = set_key(s, 'tlim', f'{2*dt:.17g}')
        s = set_key(s, 'problem_id', f'wor221_restart_{name}')
        if name == 'varcoeff':
            s = s.replace('linear_solver = fgmres\n',
                          'linear_solver = fgmres\n'
                          'fgmres_restart = 20\n'
                          'fgmres_max_iterations = 400\n'
                          'fgmres_mg_vcycles = 1\n'
                          'linear_preconditioner = mg_vcycle\n')
        s += f'\nfixed_dt = {dt:.17g}\n'
        s += ('\n<performance>\nenabled = true\nwarmup = 1\n'
              if '<performance>' not in s else '')
        (OUT / f'perf_{name}.input').write_text(s)
        print(name, dt, 2*dt)


if __name__ == '__main__':
    main()
