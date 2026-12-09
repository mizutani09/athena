#!/usr/bin/env python3
"""Derive a six-level fixed SMR sizing input from the adopted ideal weak input."""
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
    args = parser.parse_args()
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
    text = replace_once(text, 'dt = 1.0e-4', 'dt = 1.0e-5')
    text = replace_once(text, 'problem_id = final_weak64',
                        'problem_id = wor223_smr6_pilot')
    for level in range(1, 7):
        half_width = 2.0**(-level-1)
        lo, hi = 0.5-half_width, 0.5+half_width
        text += (f'\n<refinement{level}>\nlevel = {level}\n'
                 + ''.join(f'x{axis}min = {lo:.12g}\n'
                           f'x{axis}max = {hi:.12g}\n'
                           for axis in (1, 2, 3)))
    args.output.write_text(text)


if __name__ == '__main__':
    main()
