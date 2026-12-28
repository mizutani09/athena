#!/usr/bin/env python3
"""Conserved-variable self-convergence of variable-lambda B/C shock runs."""
import csv
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
NS = (512, 1024, 2048)


def state(n, mode):
    folder = HERE / f'stress_ref_n{n}' / mode
    path = folder / f'wor239_shock_{mode}.prim_x_slice.00001.athdf'
    with h5py.File(path) as h:
        x = np.concatenate(h['x1v'][:, 2:-2])
        primitive = np.concatenate([h['prim'][:, b, 0, 0, 2:-2]
                                    for b in range(len(h['x1v']))], axis=1)
        order = np.argsort(x)
        x, primitive = x[order], primitive[:, order]
        assert len(x) == n and abs(float(h.attrs['Time'])-.001) < 1e-15
    rho, pressure, u, er = primitive[0], primitive[1], primitive[2], primitive[5]
    conserved = np.array([rho, rho*u,
                          pressure/(5.0/3.0-1.0)+.5*rho*u*u, er])
    return conserved


def main():
    data = {(n, mode): state(n, mode) for n in NS for mode in 'BC'}
    rows = []
    names = ('rho', 'momentum', 'gas_energy', 'Er')
    for n in NS[:-1]:
        for mode in 'BC':
            coarse = data[n, mode]
            fine = data[2*n, mode].reshape(4, n, 2).mean(axis=2)
            for i, field in enumerate(names):
                delta = np.abs(coarse[i]-fine[i])
                rows.append(dict(n=n, comparison='N_vs_2N', mode=mode,
                                 field=field, l1=float(np.mean(delta)),
                                 linf=float(np.max(delta))))
    for n in NS:
        delta = np.abs(data[n, 'B']-data[n, 'C'])
        for i, field in enumerate(names):
            rows.append(dict(n=n, comparison='B_vs_C', mode='both',
                             field=field, l1=float(np.mean(delta[i])),
                             linf=float(np.max(delta[i]))))
    with (HERE/'stress_reference_convergence.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
