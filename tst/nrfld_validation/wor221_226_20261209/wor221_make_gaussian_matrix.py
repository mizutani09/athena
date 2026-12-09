#!/usr/bin/env python3
"""Generate matched periodic-Gaussian uniform and fixed-AMR diffusion inputs.

The root transverse width is one 8-cell cubic block. The matched uniform grid
has twice as many transverse cells and the same physical transverse extent.
"""
import argparse
from pathlib import Path
import re

LIGHT = 2.99792458e10
LENGTH = 4e10
RHO = 1e-7
EGAS = 1e7
KAPPA = 4.0
D_CODE = LIGHT / (EGAS / RHO) ** 0.5 / (3 * KAPPA * RHO * LENGTH)


def key(source: str, name: str, value: object) -> str:
    pattern = rf"(?m)^({re.escape(name)}\s*=\s*)[^\n#]+"
    result, count = re.subn(pattern, lambda m: m.group(1) + str(value), source)
    if count != 1:
        raise RuntimeError(f"{name}: found {count} entries")
    return result


def mesh_key(source: str, name: str, value: object) -> str:
    before, tail = source.split('<mesh>\n', 1)
    section, after = tail.split('<meshblock>\n', 1)
    return before + '<mesh>\n' + key(section, name, value) + '<meshblock>\n' + after


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--root-resolutions', type=int, nargs='+', default=[32, 64, 128])
    p.add_argument('--q-finest', type=float, default=16.0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    base = (Path(__file__).parent / 'wor221_amr_n64_base.input').read_text()
    for root in a.root_resolutions:
        if root % 8:
            raise ValueError('root resolution must divide into 8-cell blocks')
        finest = 2 * root
        dt = a.q_finest / (D_CODE * finest * finest)
        transverse_max = 8 / root
        for layout in ('uniform', 'amr'):
            source = base
            source = key(source, 'problem_id', f'wor221_gaussian_{layout}_n{finest}')
            source = key(source, 'nlim', 1)
            source = key(source, 'tlim', f'{dt:.17g}')
            source = key(source, 'cfl_number', 1.0)
            source = mesh_key(source, 'refinement', 'static' if layout == 'amr' else 'none')
            source = mesh_key(source, 'nx1', root if layout == 'amr' else finest)
            source = mesh_key(source, 'nx2', 8 if layout == 'amr' else 16)
            source = mesh_key(source, 'nx3', 8 if layout == 'amr' else 16)
            source = source.replace('x2max      = 0.125', f'x2max      = {transverse_max:.17g}')
            source = source.replace('x3max      = 0.125', f'x3max      = {transverse_max:.17g}')
            source = source.replace('x2max = 0.125', f'x2max = {transverse_max:.17g}')
            source = source.replace('x3max = 0.125', f'x3max = {transverse_max:.17g}')
            source = key(source, 'fgmres_threshold', '1e-10')
            source = key(source, 'nr_threshold', '1e-11')
            source = key(source, 'exact_cosine_mode', 'false')
            source = key(source, 'density_high', '1.0')
            source = key(source, 'pulse_center', '0.30')
            source = key(source, 'pulse_width', '0.07')
            source = key(source, 'erad_amplitude', '0.05')
            # Gas dynamics are disabled in the radiation-only test. A low,
            # uniform gas pressure keeps the hydro CFL above the requested dt.
            source = key(source, 'pressure', '0.01')
            source += '\nperiodic_gaussian_mode = true\n'
            source = source.replace('fgmres_threshold = 1e-10',
                                    'fgmres_threshold = 1e-10\nfgmres_restart = 20\n'
                                    'fgmres_max_iterations = 400\nfgmres_mg_vcycles = 1\n'
                                    'linear_preconditioner = mg_vcycle')
            if layout == 'uniform':
                source = re.sub(r'(?s)<refinement1>.*?(?=<hydro>)', '', source)
            dest = a.out / f'gaussian_{layout}_n{finest}.input'
            dest.write_text(source)
            print(dest, 'dt=', f'{dt:.17g}', 'D_code=', D_CODE)


if __name__ == '__main__':
    main()
