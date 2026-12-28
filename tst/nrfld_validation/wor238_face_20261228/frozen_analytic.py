#!/usr/bin/env python3
"""Frozen Cartesian PLM face-closure comparison for WOR-238.

This reproduces the explicit center closure, van Leer scalar PLM, and the
MeshBlock-end override in 54494e9e.  It is a numerical stencil study, not an
Athena++ MPI run.  Cell averages and face truth use independent quadrature and
analytic derivatives, respectively.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np


def closure(r):
    lam = (2.0 + r) / (6.0 + 3.0 * r + r * r)
    chi = lam + (lam * r) ** 2
    return lam, (3.0 - chi) / 2.0


def cell_average(n, kx, ky, phase, amplitude):
    nodes, weights = np.polynomial.legendre.leggauss(8)
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    e = np.zeros((n, n), dtype=np.float64)
    for p, wp in zip(nodes, weights):
        for q, wq in zip(nodes, weights):
            x = (ii + 0.5 + 0.5 * p) / n
            y = (jj + 0.5 + 0.5 * q) / n
            e += (wp * wq / 4.0) * np.exp(
                amplitude * np.sin(2.0 * np.pi * (kx * x + ky * y) + phase))
    return e


def vl_slope(q, axis):
    dl = q - np.roll(q, 1, axis=axis)
    dr = np.roll(q, -1, axis=axis) - q
    out = np.zeros_like(q)
    good = dl * dr > 0
    out[good] = 2.0 * dl[good] * dr[good] / (dl[good] + dr[good])
    return out


def face_values(q, axis, block, method, e=None, sigma=None):
    # A face index i lies between periodic cells i-1 and i.
    left = np.roll(q, 1, axis=axis)
    right = q
    avg = 0.5 * (left + right)
    if method == "B":
        return avg, avg
    if method == "D" or method == "D_normal_only":
        h = 1.0 / q.shape[axis]
        normal = (e - np.roll(e, 1, axis=axis)) / h
        transverse = 1 - axis
        if method == "D_normal_only":
            tangential = 0.0
        else:
            gc = (np.roll(e, -1, axis=transverse)
                  - np.roll(e, 1, axis=transverse)) / (2.0 * h)
            tangential = 0.5 * (gc + np.roll(gc, 1, axis=axis))
        ef = 0.5 * (e + np.roll(e, 1, axis=axis))
        r = np.hypot(normal, tangential) / (sigma * ef)
        return closure(r)
    slope = vl_slope(q, axis)
    l = left + 0.5 * np.roll(slope, 1, axis=axis)
    rr = right - 0.5 * slope
    if method == "A":
        idx = np.arange(q.shape[axis])
        mask1d = idx % block == 0
        mask = mask1d[:, None] if axis == 0 else mask1d[None, :]
        l = np.where(mask, avg, l)
        rr = np.where(mask, avg, rr)
    return l, rr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    amplitude, phase = 0.4, 0.31
    for kx, ky, name in [(1, 0, "normal"), (0, 1, "tangent"), (3, 4, "oblique_3_4")]:
        for rmax in (1.0e-3, 1.0, 3.0, 100.0):
            sigma = amplitude * 2.0 * np.pi * math.hypot(kx, ky) / rmax
            for n in (24, 48, 96, 192):
                e = cell_average(n, kx, ky, phase, amplitude)
                h = 1.0 / n
                grad_x = (np.roll(e, -1, axis=0) - np.roll(e, 1, axis=0)) / (2*h)
                grad_y = (np.roll(e, -1, axis=1) - np.roll(e, 1, axis=1)) / (2*h)
                lc, zc = closure(np.hypot(grad_x, grad_y) / (sigma * e))
                for axis in (0, 1):
                    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
                    x = (ii if axis == 0 else ii + 0.5) / n
                    y = (jj if axis == 1 else jj + 0.5) / n
                    theta = 2.0*np.pi*(kx*x + ky*y) + phase
                    truth_l, truth_z = closure(rmax * np.abs(np.cos(theta)))
                    mask = (ii if axis == 0 else jj) % (n//4) == 0
                    for method in ("A", "B", "C", "D", "D_normal_only"):
                        if method.startswith("D"):
                            # Direct evaluation returns (lambda, zeta).
                            dl, dz = face_values(lc, axis, n//4, method, e, sigma)
                            values = (("lambda", "common", dl, truth_l),
                                      ("zeta", "common", dz, truth_z))
                        else:
                            ll, lr = face_values(lc, axis, n//4, method)
                            zl, zr = face_values(zc, axis, n//4, method)
                            values = (("lambda", "L", ll, truth_l),
                                      ("lambda", "R", lr, truth_l),
                                      ("zeta", "L", zl, truth_z),
                                      ("zeta", "R", zr, truth_z))
                        for coeff, side, value, truth in values:
                            for region, select in (("all", np.ones_like(mask, bool)),
                                                   ("block_face", mask),
                                                   ("inside", ~mask)):
                                delta = np.abs(value[select] - truth[select])
                                rows.append(dict(field=name, rmax=rmax, n=n,
                                                 axis="x" if axis == 0 else "y",
                                                 method=method, coefficient=coeff,
                                                 side=side, region=region,
                                                 L1=float(np.mean(delta)),
                                                 Linf=float(np.max(delta)),
                                                 sigma=sigma))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")
    # The ticket's local tangential-gradient discriminator.
    l, z = closure(3.0)
    l0, z0 = closure(0.0)
    print(f"R=3 lambda={l:.16g} zeta={z:.16g}; normal-only lambda={l0:.16g} zeta={z0:.16g}")


if __name__ == "__main__":
    main()
