#!/usr/bin/env python3
"""Conserved-variable self-convergence of variable-lambda B/C shock runs."""
import csv
import argparse
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent


def state(n, mode, low_root=None, high_root=None, highest_n=2048,
          expected_time=.001):
    if low_root is None:
        folder = HERE / f'stress_ref_n{n}' / mode
        path = folder / f'wor239_shock_{mode}.prim_x_slice.00001.athdf'
    else:
        root = high_root if n == highest_n else low_root
        path = root / f'n{n}_{mode}' / f'wor239_ref_{mode}.prim_x_slice.00001.athdf'
    with h5py.File(path) as h:
        x = np.concatenate(h['x1v'][:, 2:-2])
        primitive = np.concatenate([h['prim'][:, b, 0, 0, 2:-2]
                                    for b in range(len(h['x1v']))], axis=1)
        order = np.argsort(x)
        x, primitive = x[order], primitive[:, order]
        assert len(x) == n and abs(float(h.attrs['Time'])-expected_time) < 1e-15
    rho, pressure, u, er = primitive[0], primitive[1], primitive[2], primitive[5]
    conserved = np.array([rho, rho*u,
                          pressure/(5.0/3.0-1.0)+.5*rho*u*u, er])
    return conserved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--low-root', type=Path)
    parser.add_argument('--high-root', type=Path)
    parser.add_argument('--n-start', type=int, default=512)
    parser.add_argument('--levels', type=int, default=3)
    parser.add_argument('--time', type=float, default=.001)
    parser.add_argument('--output', type=Path,
                        default=HERE/'stress_reference_convergence.csv')
    parser.add_argument('--profiles', type=Path,
                        help='Optional compressed conserved-variable profiles')
    args = parser.parse_args()
    if (args.low_root is None) != (args.high_root is None):
        parser.error('--low-root and --high-root must be supplied together')
    if args.levels < 2:
        parser.error('--levels must be at least 2')
    ns = tuple(args.n_start*2**i for i in range(args.levels))
    data = {(n, mode): state(n, mode, args.low_root, args.high_root, ns[-1],
                            args.time)
            for n in ns for mode in 'BC'}
    if args.profiles:
        np.savez_compressed(args.profiles, **{
            f'n{n}_{mode}': data[n, mode] for n in ns for mode in 'BC'})
    rows = []
    names = ('rho', 'momentum', 'gas_energy', 'Er')
    for n in ns[:-1]:
        for mode in 'BC':
            coarse = data[n, mode]
            fine = data[2*n, mode].reshape(4, n, 2).mean(axis=2)
            for i, field in enumerate(names):
                delta = np.abs(coarse[i]-fine[i])
                rows.append(dict(n=n, comparison='N_vs_2N', mode=mode,
                                 field=field, l1=float(np.mean(delta)),
                                 linf=float(np.max(delta))))
    for n in ns:
        delta = np.abs(data[n, 'B']-data[n, 'C'])
        for i, field in enumerate(names):
            rows.append(dict(n=n, comparison='B_vs_C', mode='both',
                             field=field, l1=float(np.mean(delta[i])),
                             linf=float(np.max(delta[i]))))
    with args.output.open('w', newline='') as out:
        writer = csv.DictWriter(out, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
