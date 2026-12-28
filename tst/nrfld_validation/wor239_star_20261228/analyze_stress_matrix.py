#!/usr/bin/env python3
"""Compare B/C final profiles in the difficult-case matrix."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

DEFAULT_ROOT = Path(__file__).resolve().parent / 'stress_matrix_runs'


def load(root, case, mode):
    path = root / case / mode / f'wor239_shock_{mode}.prim_x_slice.00001.athdf'
    with h5py.File(path) as h:
        x = np.concatenate(h['x1v'][:, 2:-2])
        state = np.concatenate([h['prim'][:, b, 0, 0, 2:-2]
                                for b in range(len(h['x1v']))], axis=1)
        order = np.argsort(x)
        return x[order], state[:, order], float(h.attrs['Time'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root
    rows = list(csv.DictReader((root / 'matrix.csv').open()))
    cases = sorted(case for case in {row['case'] for row in rows}
                   if all(any(row['case'] == case and row['mode'] == mode
                              and int(row['success']) == 1 for row in rows)
                          for mode in 'BC'))
    results = []
    for case in cases:
        state = {}
        for mode in 'BC':
            x, q, time = load(root, case, mode)
            state[mode] = q
            assert np.isfinite(q).all()
        assert state['B'].shape == state['C'].shape
        for field, idx in [('rho', 0), ('pressure', 1), ('velocity', 2), ('Er', 5)]:
            b, c = state['B'][idx], state['C'][idx]
            gap = np.abs(b-c)
            results.append(dict(case=case, time=time, field=field,
                                l1_abs=float(np.mean(gap)),
                                max_abs=float(np.max(gap)),
                                l1_relative_to_C=float(np.sum(gap)/np.sum(np.abs(c))),
                                max_pointwise_relative_to_C=float(
                                    np.max(gap/np.maximum(np.abs(c), 1e-12)))))
    with (root / 'pair_differences.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    main()
