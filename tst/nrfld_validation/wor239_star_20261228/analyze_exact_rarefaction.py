#!/usr/bin/env python3
"""Cell-average error against the exact fixed-lambda 3-family rarefaction fan."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

GAMMA = 5.0 / 3.0
A = GAMMA * 0.6
B = 8.0 / 9.0
NODES, WEIGHTS = np.polynomial.legendre.leggauss(32)


def sound(rho):
    return np.sqrt(A * rho ** (2.0 / 3.0) + B * rho ** (1.0 / 3.0))


def potential(rho):
    y = np.cbrt(rho)
    return 3.0 * (np.sqrt(y * (A*y + B))
                  + B / np.sqrt(A) * np.arcsinh(np.sqrt(A*y / B)))


def velocity(rho):
    return potential(rho) - potential(1.0) - sound(1.0)


def fan(x, time, rho_l, rho_r):
    speed_l = velocity(rho_l) + sound(rho_l)
    speed_r = velocity(rho_r) + sound(rho_r)
    xi = (x - 0.5) / time
    low = np.full_like(xi, rho_l)
    high = np.full_like(xi, rho_r)
    for _ in range(70):
        mid = 0.5 * (low + high)
        choose_upper = velocity(mid) + sound(mid) < xi
        low = np.where(choose_upper, mid, low)
        high = np.where(choose_upper, high, mid)
    rho = np.where(xi <= speed_l, rho_l,
                   np.where(xi >= speed_r, rho_r, 0.5 * (low + high)))
    u = velocity(rho)
    p = 0.6 * rho ** GAMMA
    er = 2.0 * rho ** (4.0 / 3.0)
    return np.array([rho, rho*u, p/(GAMMA-1.0)+0.5*rho*u*u, er])


def exact_average(x, n, time, rho_l, rho_r):
    # Split cells at both fan edges: the solution is continuous there but its
    # derivative is not, so one unsplit quadrature can bias small B/C gaps.
    edges = [0.5 + (velocity(rho) + sound(rho))*time
             for rho in (rho_l, rho_r)]
    mean = np.empty((4, len(x)))
    for i, center in enumerate(x):
        left, right = center-0.5/n, center+0.5/n
        cuts = [left] + [edge for edge in edges if left < edge < right] + [right]
        integral = np.zeros(4)
        for a, b in zip(cuts[:-1], cuts[1:]):
            points = 0.5*(a+b) + 0.5*(b-a)*NODES
            integral += 0.5*(b-a) * (fan(points, time, rho_l, rho_r) @ WEIGHTS)
        mean[:, i] = integral*n
    rho, mom, energy, er = mean
    return {'rho': rho, 'press': (GAMMA-1.0)*(energy-0.5*mom*mom/rho),
            'vel1': mom/rho, 'Er': er}


def load(folder, mode):
    path = folder / mode / f'wor239_fan_{mode}.prim_x_slice.00001.athdf'
    with h5py.File(path) as h:
        x = np.concatenate([v[2:-2] for v in h['x1v'][:]])
        state = np.concatenate([h['prim'][:, block, 0, 0, 2:-2]
                                for block in range(len(h['x1v']))], axis=1)
        order = np.argsort(x)
        return x[order], state[:, order], float(h.attrs['Time']), int(h.attrs['NumCycles'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--rho-l', type=float, default=0.2)
    parser.add_argument('--rho-r', type=float, default=5.0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for folder in args.folders:
        for mode in 'BC':
            x, state, time, cycles = load(folder, mode)
            n = len(x)
            exact = exact_average(x, n, time, args.rho_l, args.rho_r)
            for name, index in [('rho', 0), ('press', 1), ('vel1', 2), ('Er', 5)]:
                error = state[index] - exact[name]
                rows.append({'folder': folder.name, 'n': n, 'mode': mode,
                             'time': time, 'cycles': cycles, 'variable': name,
                             'l1': float(np.mean(np.abs(error))),
                             'linf': float(np.max(np.abs(error))),
                             'signed_mean': float(np.mean(error)),
                             'min_state': float(np.min(state[index]))})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
