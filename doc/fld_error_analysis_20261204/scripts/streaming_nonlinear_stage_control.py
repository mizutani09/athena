#!/usr/bin/env python3
"""One-stage 1D FLD control: frozen coefficient versus nonlinear closure.

Uses exact constant-opacity, boundary-ghost and face-average formulas of the
streaming pgen/FLD solver. This is a controlled stage equation, not a new
Athena++ time integrator or a full nonlagged simulation.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from analyze_streaming_one_step import C_LIGHT, CHI, load

LEFT, RIGHT = 1., 1e-10


def face_flux(e, dx, frozen_d=None):
    ext = np.r_[LEFT, e, RIGHT]
    face = .5*(ext[:-1]+ext[1:])
    grad = np.diff(ext)/dx
    if frozen_d is None:
        r = np.abs(grad)/(CHI*np.maximum(face, 1e-300))
        lam = (2+r)/(6+3*r+r*r)
        d = C_LIGHT*lam/CHI
    else:
        d = frozen_d
    return -d*grad, d


def solve(path, output):
    files = sorted(path.glob("*.uov_x_early.*.athdf"))
    x, old, t0 = load(files[0]); _, executed, t1 = load(files[1])
    assert t0 == 0 and t1 > 0
    dt = t1-t0; dx = float(np.median(np.diff(x)))
    _, d0 = face_flux(old, dx)
    a = dt*d0/dx**2
    matrix = diags((-a[1:-1], 1+a[:-1]+a[1:], -a[1:-1]),
                   (-1, 0, 1), format="csc")
    rhs = old.copy(); rhs[0] += a[0]*LEFT; rhs[-1] += a[-1]*RIGHT
    frozen = spsolve(matrix, rhs)
    frozen_error = float(np.max(np.abs(frozen-executed)))
    assert frozen_error < 1e-10, frozen_error

    def residual(new):
        flux, _ = face_flux(new, dx)
        return new-old+dt*np.diff(flux)/dx

    first_dark = int(np.flatnonzero(old < .5)[0])
    guess = old.copy()
    for i in range(first_dark, len(old)):
        guess[i] = RIGHT + .025**(i-first_dark+1)
    result = root(residual, guess, method="hybr",
                  options={"xtol": 1e-12, "maxfev": 10000})
    nonlinear = result.x
    max_residual = float(np.max(np.abs(result.fun)))
    assert result.success and max_residual < 1e-8 and np.min(nonlinear) >= 0
    stats = {
        "run": str(path), "n": len(old), "dx_cm": dx, "dt_s": dt,
        "frozen_linear_stage_matches_Athena_max_abs": frozen_error,
        "nonlinear_stage_solver_success": bool(result.success),
        "nonlinear_stage_max_residual": max_residual,
        "first_dark_cell_x_cm": float(x[first_dark]),
        "first_dark_cell_erad": {
            "frozen": float(frozen[first_dark]),
            "nonlinear": float(nonlinear[first_dark]),
            "ratio_nonlinear_over_frozen": float(nonlinear[first_dark]/frozen[first_dark]),
        },
        "new_energy_right_of_x20_erg_cm2": {
            "frozen": float(np.sum((frozen-old)[x>20])*dx),
            "nonlinear": float(np.sum((nonlinear-old)[x>20])*dx),
        },
        "new_energy_right_of_x40_erg_cm2": {
            "frozen": float(np.sum((frozen-old)[x>40])*dx),
            "nonlinear": float(np.sum((nonlinear-old)[x>40])*dx),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    stem = f"streaming_nonlinear_stage_n{len(old)}"
    (output/(stem+".json")).write_text(json.dumps(stats, indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.plot(x, old, label="initial")
    ax.plot(x, executed, label="Athena++ frozen stage", lw=2)
    ax.plot(x, frozen, ":", label="reconstructed frozen stage", lw=1.5)
    ax.plot(x, nonlinear, label="nonlinear face closure control")
    ax.set_yscale("log"); ax.set_ylim(1e-11, 2); ax.set_xlim(8, 45)
    ax.set_xlabel("x (cm)"); ax.set_ylabel("Radiation energy (erg cm$^{-3}$)")
    ax.legend()
    fig.savefig(output/(stem+".png"), dpi=180)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    solve(args.run, args.out)
