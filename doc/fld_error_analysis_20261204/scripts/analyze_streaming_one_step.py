#!/usr/bin/env python3
"""Compare frozen and recomputed FLD face fluxes after one streaming step.

The post-step face flux with initial coefficients is a diagnostic reconstruction
of the operator, not an isolated lag-induced shift in the entire RK solution.
"""
import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

C_LIGHT = 2.99792458e10
CHI = 1e-7


def load(path):
    with h5py.File(path) as h:
        names = [n.decode() for n in h.attrs["VariableNames"]]
        loc = h["LogicalLocations"][:]
        xraw = h["user_out_var"][names.index("x"), :, 0, 0]
        eraw = h["user_out_var"][names.index("Erad"), :, 0, 0]
        n = len(loc)*len(xraw[0])
        x = np.empty(n); e = np.empty(n)
        for b, (ix, _, _) in enumerate(loc):
            s = slice(ix*len(xraw[b]), (ix+1)*len(xraw[b]))
            x[s] = xraw[b]; e[s] = eraw[b]
        return x, e, float(h.attrs["Time"])


def closure(e, dx):
    face = .5*(e[:-1]+e[1:])
    grad = np.diff(e)/dx
    r = np.abs(grad)/(CHI*np.maximum(face, 1e-300))
    lam = (2+r)/(6+3*r+r*r)
    d = C_LIGHT*lam/CHI
    return face, grad, r, lam, d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    files = sorted(args.run.glob("*.uov_x_early.*.athdf"))
    assert len(files) >= 2
    x0, e0, t0 = load(files[0]); x1, e1, t1 = load(files[1])
    assert np.allclose(x0, x1) and t0 == 0 and t1 > 0
    dx = float(np.median(np.diff(x0)))
    face0, grad0, r0, lam0, d0 = closure(e0, dx)
    face1, grad1, r1, lam1, d1 = closure(e1, dx)
    f_frozen = -d0*grad1
    f_updated = -d1*grad1
    expected = C_LIGHT*face1
    xf = .5*(x1[:-1]+x1[1:])
    balance_frozen = e1[1:-1]-e0[1:-1]+(t1-t0)*np.diff(f_frozen)/dx
    balance_updated = e1[1:-1]-e0[1:-1]+(t1-t0)*np.diff(f_updated)/dx
    # The initial discontinuity is the only face with nonzero initial gradient.
    initial_interface = int(np.argmax(np.abs(grad0)))
    newly_lit = ((e0[:-1] < 1e-6) & (e0[1:] < 1e-6)
                 & (face1 > 1e-6) & (np.abs(grad1) > 0))
    active = np.where(newly_lit)[0]
    stats = {
        "initial_file": str(files[0]), "post_step_file": str(files[1]),
        "dt_s": t1-t0, "dx_cm": dx,
        "max_absolute_frozen_operator_balance_erg_cm3": float(np.max(np.abs(balance_frozen))),
        "max_absolute_recomputed_operator_balance_erg_cm3": float(np.max(np.abs(balance_updated))),
        "max_absolute_cell_update_erg_cm3": float(np.max(np.abs(e1-e0))),
        "initial_interface_face_x_cm": float(.5*(x0[initial_interface]+x0[initial_interface+1])),
        "initial_interface": {
            "R_old": float(r0[initial_interface]),
            "R_new": float(r1[initial_interface]),
            "lambda_old": float(lam0[initial_interface]),
            "lambda_new": float(lam1[initial_interface]),
            "D_old_over_new": float(d0[initial_interface]/d1[initial_interface]),
            "frozen_flux_over_recomputed": float(f_frozen[initial_interface]/f_updated[initial_interface]),
            "frozen_flux_over_cEface": float(f_frozen[initial_interface]/expected[initial_interface]),
            "recomputed_flux_over_cEface": float(f_updated[initial_interface]/expected[initial_interface]),
        },
        "newly_lit_flat_region_face_count": len(active),
        "newly_lit_face_Dold_over_Dnew_quantiles": np.quantile(d0[active]/d1[active],
                                                         [0, .1, .5, .9, 1]).tolist(),
        "newly_lit_face_frozen_flux_over_cE_quantiles": np.quantile(np.abs(f_frozen[active])/
                                                        np.maximum(expected[active],1e-300),
                                                        [0, .1, .5, .9, 1]).tolist(),
        "newly_lit_face_recomputed_flux_over_cE_quantiles": np.quantile(np.abs(f_updated[active])/
                                                        np.maximum(expected[active],1e-300),
                                                        [0, .1, .5, .9, 1]).tolist(),
        "newly_lit_face_erad_mean": float(face1[active].mean()),
        "newly_lit_region_x_cm": [float(xf[active].min()), float(xf[active].max())],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"streaming_one_step_closure.json").write_text(json.dumps(stats, indent=2)+"\n")
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    axes[0].plot(x0,e0,label="initial E")
    axes[0].plot(x1,e1,label="after one RK step E")
    axes[0].set_ylabel("E (erg cm$^{-3}$)")
    axes[0].legend()
    axes[1].plot(xf, f_frozen/np.maximum(expected,1e-300),label="frozen-coefficient F / c Eface")
    axes[1].plot(xf, f_updated/np.maximum(expected,1e-300),label="recomputed FLD F / c Eface")
    axes[1].axhline(1,color="black",lw=.8)
    axes[1].set_ylabel("face flux ratio")
    axes[1].set_xlabel("x (cm)")
    axes[1].set_xlim(5, 25)
    axes[1].set_ylim(-.2, 5)
    axes[1].legend()
    fig.savefig(args.out/"streaming_one_step_closure.png",dpi=180)
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()
