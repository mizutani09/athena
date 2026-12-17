#!/usr/bin/env python3
"""Prepare the 20 standard RK2 waves and three controls from completed VL2 inputs."""
from pathlib import Path

from prepare_rk2 import prepare

HERE = Path(__file__).resolve().parent
PILOT = 'strong_fast_n64_a1e-05_dt0.002'


def main():
    names = []
    for case, mode in [('strong', 'fast'), ('strong', 'slow'),
                       ('weak', 'fast'), ('weak', 'slow'),
                       ('weak', 'alfven')]:
        for nx in (64, 128, 256, 512):
            names.append(prepare(case, mode, nx).name)
    names.append(prepare('strong', 'fast', 64, dt_cap=.00075).name)
    names.append(prepare('strong', 'fast', 512, dt_cap=.00008).name)
    names.append(prepare('strong', 'fast', 64, amplitude=3e-6).name)
    assert len(names) == len(set(names)) == 23
    assert names[0] == PILOT
    (HERE / 'array_cases.txt').write_text('\n'.join(names[1:]) + '\n')
    print(f'Prepared {len(names)} isolated RK2 inputs; pilot={PILOT}')


if __name__ == '__main__':
    main()
