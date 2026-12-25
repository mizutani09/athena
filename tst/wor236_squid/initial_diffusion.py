#!/usr/bin/env python3
"""Reconstruct initial PGen face diffusion numbers; no evolved state is used."""
import argparse
import csv
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    n = 256
    dx = 4.0/n
    x = (np.arange(n) + .5)*dx
    wave = np.sin(2*np.pi*x)
    shape = wave[:, None, None]*wave[None, :, None]*wave[None, None, :]
    rho = 1000.0*(1.0 + .05*shape)
    pressure = 600.0*(1.0 + .02*shape)
    # The proportionality a_r cancels from R=|grad Er|/(sigma Er).
    er = (pressure/rho)**4
    sigma = rho*1.0e-18*1.495978707e13
    c = 2.99792458e10/np.sqrt(1.0e-9/1.0e-18)
    face_d = []
    face_lambda = []
    for axis in range(3):
        plus = np.roll(er, -1, axis)
        grad_components = []
        for j in range(3):
            if j == axis:
                grad_components.append((plus-er)/dx)
            else:
                grad_components.append(.25/dx*(np.roll(er, -1, j)-np.roll(er, 1, j)
                                      + np.roll(plus, -1, j)-np.roll(plus, 1, j)))
        grad = np.hypot(grad_components[0], np.hypot(grad_components[1], grad_components[2]))
        sf = .5*(sigma + np.roll(sigma, -1, axis))
        rf = grad/(sf*(er+plus)*.5)
        lam = (2.0+rf)/(6.0+3.0*rf+rf*rf)
        face_lambda.append(lam.ravel())
        face_d.append((c*lam/sf).ravel())
    coeff = np.concatenate(face_d)
    lam = np.concatenate(face_lambda)
    print("initial face lambda min/median/max", np.min(lam), np.median(lam), np.max(lam))
    rows = []
    for dt in (1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
        fac = dt/dx**2
        coupling = c*sigma*dt
        rows.append({"dt": dt, "face_diffusion_min": np.min(coeff)*fac,
                     "face_diffusion_median": np.median(coeff)*fac,
                     "face_diffusion_max": np.max(coeff)*fac,
                     "coupling_min": np.min(coupling),
                     "coupling_median": np.median(coupling),
                     "coupling_max": np.max(coupling),
                     "grid": "256^3", "dx": dx,
                     "method": "analytic PGen initial state, NRFLD face stencil and limiter"})
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
