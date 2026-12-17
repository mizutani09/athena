#!/usr/bin/env python3
"""Prepare matched fixed-SMR and uniform pulse runs at five locations."""
from pathlib import Path

ROOT = Path('/mnt/d/output/simulation/wor216_shifted_pulse_20261218')
SOURCE = Path('/mnt/d/output/simulation/wor216_sinusoidal_pulse_20261217/inputs')
POSITIONS = {
    'center': (0.5, 0.5, 0.5),
    'face': (0.25, 0.5, 0.5),
    'coarse': (0.125, 0.5, 0.5),
    'diagonal': (0.375, 0.625, 0.375),
    'corner': (0.25, 0.25, 0.25),
}
CASES = ('u32', 'u40', 'u64', 'u80', 'u128', 's32', 's64')

def main():
    dest = ROOT / 'inputs'
    dest.mkdir(parents=True, exist_ok=True)
    for position, center in POSITIONS.items():
        for case in CASES:
            src = (SOURCE / f'{case}.in').read_text()
            src = src.replace(f'problem_id = sinusoidal_gaussian_{case}',
                              f'problem_id = shifted_{position}_{case}')
            src += '\ngaussian_periodic_images = true\n'
            for axis, value in zip('xyz', center):
                src += f'gaussian_center_{axis} = {value}\n'
            (dest / f'{position}_{case}.in').write_text(src)

if __name__ == '__main__':
    main()
