#!/usr/bin/env python3
"""Full 1D optically thin control: exact frozen stage vs nonlinear face closure.

The frozen tridiagonal solve must match Athena++'s archived profile before the
nonlinear counterfactual is interpreted. This pgen has constant opacity, no
gas coupling or explicit radiation advection, and fixed Dirichlet ghosts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_banded

from streaming_nonlinear_stage_control import LEFT, RIGHT, face_flux
from analyze_streaming_one_step import C_LIGHT, CHI, load


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contour(x, e, level):
    indexes = np.flatnonzero(e < level)
    if len(indexes) == 0 or indexes[0] == 0:
        return None
    i = indexes[0]
    return float(np.interp(level, (e[i], e[i-1]), (x[i], x[i-1])))


def frozen_step(old, dx, dt):
    _, d = face_flux(old, dx)
    a = dt*d/dx**2
    ab = np.zeros((3, len(old)))
    ab[1] = 1+a[:-1]+a[1:]
    ab[0, 1:] = -a[1:-1]
    ab[2, :-1] = -a[1:-1]
    rhs = old.copy(); rhs[0] += a[0]*LEFT; rhs[-1] += a[-1]*RIGHT
    return solve_banded((1,1), ab, rhs, check_finite=False)


def nonlinear_step(old, dx, dt, tol=1e-9):
    e = old.copy()
    n = len(old)
    qdt = dt/dx
    for iteration in range(30):
        ext = np.r_[LEFT, e, RIGHT]
        left, right = ext[:-1], ext[1:]
        half = .5*(left+right)
        delta = left-right
        sign = np.where(delta >= 0, 1., -1.)
        r = np.abs(delta)/(CHI*dx*np.maximum(half, 1e-300))
        den = r*r+3*r+6
        g = r*(r+2)/den
        gp = (r*r+12*r+12)/(den*den)
        f = C_LIGHT*half*g*sign
        dleft = C_LIGHT*(sign*.5*g+gp*right/(CHI*dx*half))
        dright = C_LIGHT*(sign*.5*g-gp*left/(CHI*dx*half))
        residual = e-old+qdt*np.diff(f)
        norm = np.max(np.abs(residual))
        if norm < tol:
            return e, iteration, norm
        ab = np.zeros((3,n))
        ab[1] = 1+qdt*(dleft[1:]-dright[:-1])
        ab[0,1:] = qdt*dright[1:-1]
        ab[2,:-1] = -qdt*dleft[1:-1]
        step = solve_banded((1,1),ab,-residual,check_finite=False)
        scale = 1.
        while scale >= 2**-25:
            trial = e+scale*step
            if np.min(trial) > 0:
                trial_flux, _ = face_flux(trial,dx)
                trial_norm = np.max(np.abs(trial-old+qdt*np.diff(trial_flux)))
                if trial_norm < norm:
                    e = trial
                    break
            scale *= .5
        else:
            raise RuntimeError(f"nonlinear line search stalled at residual {norm}")
    raise RuntimeError(f"nonlinear stage did not converge: residual {norm}")


def evaluate(case_dir, output, dt_divisor, dt_seconds):
    initial = next(case_dir.glob("*.uov_x_final.00000.athdf"))
    final = next(case_dir.glob("*.uov_x_final.00001.athdf"))
    x, start, _ = load(initial)
    _, observed, _ = load(final)
    dx = float(np.median(np.diff(x)))
    dt0 = dt_seconds if dt_seconds is not None else dx/C_LIGHT/dt_divisor
    tlim = 2e-9
    e_frozen, e_nonlinear = start.copy(), start.copy()
    t = 0.; cycles = 0; max_newton = 0; max_nonlinear_residual = 0.
    while t < tlim-1e-20:
        dt = min(dt0, tlim-t)
        e_frozen = frozen_step(e_frozen,dx,dt)
        e_nonlinear, iterations, residual = nonlinear_step(e_nonlinear,dx,dt)
        max_newton = max(max_newton,iterations)
        max_nonlinear_residual = max(max_nonlinear_residual,residual)
        t += dt; cycles += 1
    error = float(np.max(np.abs(e_frozen-observed)))
    assert error < 1e-6, (case_dir,error)
    def metrics(e):
        x10 = contour(x,e,.1);x50=contour(x,e,.5);x90=contour(x,e,.9)
        return {"x10_cm":x10,"x50_cm":x50,"x90_cm":x90,
                "width_10_90_cm":x10-x90,
                "x50_delay_from_x0_plus_ct_cm":10+C_LIGHT*tlim-x50,
                "integrated_energy_erg_cm2":float(np.sum(e)*dx)}
    n = len(x)
    stats = {"case":str(case_dir),"initial_sha256":sha(initial),
             "archived_final_sha256":sha(final),"n":n,"dx_cm":dx,
             "dt_divisor":dt_divisor,"dt_override_s":dt_seconds,
             "dt_nominal_s":dt0,"cycles":cycles,"time_s":t,
             "frozen_match_to_Athena_max_abs_erg_cm3":error,
             "nonlinear_max_newton_iterations":max_newton,
             "nonlinear_max_accepted_residual":max_nonlinear_residual,
             "frozen":metrics(e_frozen),"nonlinear":metrics(e_nonlinear)}
    stats["lag_contribution_to_x50_cm"] = stats["nonlinear"]["x50_cm"]-stats["frozen"]["x50_cm"]
    stats["lag_contribution_to_width_cm"] = stats["frozen"]["width_10_90_cm"]-stats["nonlinear"]["width_10_90_cm"]
    output.mkdir(parents=True,exist_ok=True)
    stem=f"streaming_full_stage_n{n}" + ("_fixed" if dt_seconds is not None else
                                       (f"_d{dt_divisor}" if dt_divisor != 20 else ""))
    (output/(stem+".json")).write_text(json.dumps(stats,indent=2)+"\n")
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    for ax in axes:
        ax.plot(x,observed,label="Athena++ archived",lw=2)
        ax.plot(x,e_frozen,":",label="reconstructed frozen",lw=1)
        ax.plot(x,e_nonlinear,label="nonlinear face closure")
        ax.axvline(10+C_LIGHT*tlim,color="black",ls="--",lw=.8,label="x0+ct")
    axes[0].set_ylim(-.05,1.05);axes[0].set_ylabel("E (erg cm$^{-3}$)")
    axes[1].set_yscale("log");axes[1].set_ylim(1e-10,2)
    axes[1].set_ylabel("E (erg cm$^{-3}$)");axes[1].set_xlabel("x (cm)")
    axes[1].set_xlim(40,95);axes[0].legend(fontsize=8)
    fig.savefig(output/(stem+".png"),dpi=180)
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dt-divisor",type=int,default=20)
    p.add_argument("--dt-seconds",type=float)
    a=p.parse_args();evaluate(a.case,a.out,a.dt_divisor,a.dt_seconds)
