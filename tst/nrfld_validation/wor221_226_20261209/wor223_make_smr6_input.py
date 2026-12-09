#!/usr/bin/env python3
"""Derive a five- or six-level fixed SMR input from the adopted ideal weak input."""
import argparse
from pathlib import Path


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence: {old!r}; got {text.count(old)}")
    return text.replace(old, new, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--levels', type=int, choices=(5, 6), default=6)
    parser.add_argument('--dt', type=float, default=1e-5)
    args = parser.parse_args()
    if not 0 < args.dt <= 1e-5:
        raise ValueError('pilot dt must be in (0, 1e-5]')
    text = args.base.read_text()
    text = replace_once(text, 'nlim = 31', 'nlim = 3')
    text = replace_once(text, '<mesh>\n', '<mesh>\nrefinement = static\n')
    for key in ('nx1', 'nx2', 'nx3'):
        old = f'{key} = 64\n'
        if text.count(old) != 2:
            raise ValueError(f'expected mesh and meshblock {key}; got {text.count(old)}')
        text = text.replace(old, f'{key} = 128\n', 1)
    text = replace_once(text,
                        '<meshblock>\nnx1 = 64\nnx2 = 64\nnx3 = 64\n',
                        '<meshblock>\nnx1 = 16\nnx2 = 16\nnx3 = 16\n')
    text = replace_once(text, 'dt = 1.0e-4', f'dt = {args.dt:.12g}')
    text = replace_once(text, 'problem_id = final_weak64',
                        f'problem_id = wor223_smr{args.levels}_pilot')
    for level in range(1, args.levels + 1):
        half_width = 2.0**(-level-1)
        lo, hi = 0.5-half_width, 0.5+half_width
        text += (f'\n<refinement{level}>\nlevel = {level}\n'
                 + ''.join(f'x{axis}min = {lo:.12g}\n'
                           f'x{axis}max = {hi:.12g}\n'
                           for axis in (1, 2, 3)))
    args.output.write_text(text)


if __name__ == '__main__':
    main()
