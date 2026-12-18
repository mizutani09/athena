#!/usr/bin/env python3
"""Prepare matched fixed-medium Gaussian memory comparisons with 32^3 blocks."""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def setting(section: str, key: str, value: str) -> str:
    pattern = rf'(?m)^({re.escape(key)}\s*=\s*)[^\n]*$'
    out, n = re.subn(pattern, lambda m: m.group(1) + value, section)
    if n != 1:
        raise ValueError(f'{key}: expected one occurrence in section, got {n}')
    return out


def modify(base: str, name: str, nx: int, refine: bool, steps: int) -> str:
    chunks = re.split(r'(?=^<[A-Za-z0-9_]+>\s*$)', base, flags=re.M)
    for i, chunk in enumerate(chunks):
        if not chunk.startswith('<'):
            continue
        tag = chunk.splitlines()[0]
        if tag == '<job>':
            chunk = setting(chunk, 'problem_id', name)
        elif tag == '<time>':
            chunk = setting(chunk, 'nlim', str(steps))
            chunk = setting(chunk, 'tlim', f'{steps * .00025:.12g}')
        elif tag == '<mesh>':
            chunk = setting(chunk, 'refinement', 'static' if refine else 'none')
            for axis in (1, 2, 3):
                chunk = setting(chunk, f'nx{axis}', str(nx))
        elif tag == '<meshblock>':
            for axis in (1, 2, 3):
                chunk = setting(chunk, f'nx{axis}', '32')
        elif tag == '<refinement1>' and not refine:
            chunk = ''
        elif tag == '<problem>':
            for axis in ('x', 'y', 'z'):
                chunk = setting(chunk, f'gaussian_center_{axis}', '0.5')
        chunks[i] = chunk
    return ''.join(chunks)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('base', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base = args.base.read_text()
    for name, nx, refine in (('u128', 128, False),
                             ('s128_256', 128, True),
                             ('u256', 256, False)):
        for label, steps in (('pilot6', 6), ('full', 120)):
            path = args.out / f'{name}_{label}.in'
            path.write_text(modify(base, f'mb32_{name}_{label}', nx, refine, steps))
            print(path)


if __name__ == '__main__':
    main()
