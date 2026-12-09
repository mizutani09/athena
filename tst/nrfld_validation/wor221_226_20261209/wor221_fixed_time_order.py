#!/usr/bin/env python3
"""Strict same-physical-time spatial-error control for Gaussian diffusion."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import shutil
import subprocess

import h5py
import numpy as np

from wor221_analyze_full_history import analytic, weighted_relative, BACKGROUND


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('inputs', type=Path)
    p.add_argument('raw', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--dt', type=float, default=0.015635816962413378)
    a = p.parse_args()
    a.raw.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for input_file in sorted(a.inputs.glob('gaussian_*.input')):
        case = a.raw / input_file.stem
        (case / 'output').mkdir(parents=True, exist_ok=True)
        s = input_file.read_text()
        s, count = re.subn(r'(?m)^(tlim\s*=\s*)[^\n#]+',
                           lambda m: m.group(1)+f'{a.dt:.17g}', s)
        assert count == 1
        (case / 'input.used').write_text(s)
        options = ['nrfld/linear_preconditioner=mg_vcycle',
                   'nrfld/fgmres_threshold=1e-13',
                   'nrfld/fgmres_restart=64']
        (case / 'provenance.txt').write_text(
            'publication_source_commit=54494e9ee31c8abf87e2a7b9429748516383dd5d\n'
            'publication_src_tree=62db17d416cd7f2e733b134d95f939a7c33746cf\n'
            f'diagnostic_binary_sha256={sha256(a.binary)}\n'
            f'input_sha256={sha256(case / "input.used")}\n')
        cmd = ['/usr/bin/time', '-v', '-o', 'resources.txt', str(a.binary.resolve()),
               '-i', 'input.used', '-d', 'output', *options]
        with (case / 'stdout.log').open('w') as stdout, \
                (case / 'stderr.log').open('w') as stderr:
            proc = subprocess.run(cmd, cwd=case, stdout=stdout, stderr=stderr)
        (case / 'exit_code.txt').write_text(str(proc.returncode)+'\n')
        if proc.returncode:
            raise RuntimeError(f'{input_file}: solver returned {proc.returncode}')
        log = (case / 'stdout.log').read_text()
        solves = re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+) '
                            r'relative_residual=([\d.eE+-]+)', log)
        if len(solves) != 1 or float(solves[0][1]) > 1e-13:
            raise RuntimeError(f'{case}: strict solve failed: {solves}')
        if re.findall(r'\[NR\] status=converged iterations=(\d+)', log) != ['1']:
            raise RuntimeError(f'{case}: Newton failed')
        final = sorted((case / 'output').glob('*.athdf'))[-1]
        with h5py.File(final) as f:
            er = np.asarray(f['user_out_var'][0], dtype=np.float64)
            x = np.broadcast_to(np.asarray(f['x1v'])[:, None, None, :], er.shape)
            dx = np.diff(np.asarray(f['x1f']), axis=1)
            dy = np.diff(np.asarray(f['x2f']), axis=1)
            dz = np.diff(np.asarray(f['x3f']), axis=1)
            vol = dx[:, None, None, :] * dy[:, None, :, None] * dz[:, :, None, None]
            vol = np.broadcast_to(vol, er.shape)
            width = np.broadcast_to(dx[:, None, None, :], er.shape)
            time = float(f.attrs['Time'])
        be = analytic(x, width, time, 'be')
        cont = analytic(x, width, time, 'continuous')
        contrast = be - BACKGROUND
        hst = next((case / 'output').glob('*.hst'))
        with hst.open() as f:
            next(f)
            names = re.findall(r'\[\d+\]=([^\s]+)', next(f))
        hist = np.loadtxt(hst, comments='#')
        col = {name: hist[:, i] for i, name in enumerate(names)}
        row = dict(layout='amr' if '_amr_' in input_file.stem else 'uniform',
                   finest_n=int(input_file.stem.split('_n')[-1]),
                   time=time, iterations=int(solves[0][0]),
                   true_residual=float(solves[0][1]),
                   error_be=weighted_relative(er, be, vol, contrast),
                   error_continuous=weighted_relative(er, cont, vol, contrast),
                   min_er=float(er.min()), active_leaf_cells=er.size,
                   mass_relative_change=abs(col['mass'][-1]-col['mass'][0])/abs(col['mass'][0]),
                   er_relative_change=abs(col['Er_volume'][-1]-col['Er_volume'][0])
                                      /abs(col['Er_volume'][0]))
        rows.append(row)
        print(row, flush=True)
    with (a.out / 'fixed_physical_time_spatial_error.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
