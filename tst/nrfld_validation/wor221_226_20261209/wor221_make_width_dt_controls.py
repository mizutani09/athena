#!/usr/bin/env python3
"""Generate fixed-cells-per-width and fixed-physical-time Gaussian controls."""
import argparse
from pathlib import Path

from wor221_make_gaussian_matrix import key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original_inputs', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dt64 = 0.062543267849653514
    common_dt = dt64 / 16  # finest baseline dt; below the CFL cap on all grids
    for series in ('B', 'C'):
        for n in (64, 128, 256):
            source = (args.original_inputs / f'gaussian_uniform_n{n}.input').read_text()
            width = 0.07 * 64 / n if series == 'B' else 0.07
            dt = dt64 * (64 / n)**2 if series == 'B' else common_dt
            source = key(source, 'problem_id', f'wor221_gaussian_{series}_uniform_n{n}')
            source = key(source, 'pulse_width', f'{width:.17g}')
            source = key(source, 'tlim', f'{dt:.17g}')
            dest = args.output / f'gaussian_{series}_uniform_n{n}.input'
            dest.write_text(source)
            print(dest, 'width', width, 'dt', dt,
                  'q', (n / 64)**2 if series == 'C' else 16)


if __name__ == '__main__':
    main()
