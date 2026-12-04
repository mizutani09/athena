#!/usr/bin/env python3
"""Refine the validated new-state 1D streaming closure beyond the 13 archived grids."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_streaming_one_step import C_LIGHT, CHI, load
from streaming_full_stage_control import contour, nonlinear_step
from streaming_nonlinear_stage_control import LEFT, RIGHT, face_flux

X0_FACE = 10.15625
TLIM = 2e-9
DOMAIN = 100.


def solve(n, courant, tolerance=1e-9):
    dx = DOMAIN/n
    x = (np.arange(n)+.5)*dx
    old = np.where(x < X0_FACE, LEFT, RIGHT).astype(float)
    initial_face=int(round(X0_FACE/dx))
    initial_flux,_=face_flux(old,dx)
    initial_left=float(old[initial_face-1])
    initial_right=float(old[initial_face])
    initial_r=abs(initial_left-initial_right)/(CHI*dx*.5*(initial_left+initial_right))
    dt0 = courant*dx/C_LIGHT
    e, t, cycles, max_iter, max_res = old, 0., 0, 0, 0.
    tic = time.monotonic()
    while t < TLIM-1e-20:
        dt = min(dt0, TLIM-t)
        e, iters, res = nonlinear_step(e, dx, dt, tol=tolerance)
        max_iter = max(max_iter, iters)
        max_res = max(max_res, res)
        t += dt
        cycles += 1
    x10, x50, x90 = (contour(x,e,v) for v in (.1,.5,.9))
    final_flux,_=face_flux(e,dx)
    final_face=int(np.clip(round(x50/dx),1,n-1))
    return {"n":n,"dx_cm":dx,"courant":courant,"dt_nominal_s":dt0,
            "nonlinear_absolute_tolerance_erg_cm3":tolerance,
            "cycles":cycles,"time_s":t,"wall_seconds":time.monotonic()-tic,
            "max_newton_iterations":max_iter,"max_stage_residual_erg_cm3":max_res,
            "front_x10_cm":x10,"front_x50_cm":x50,"front_x90_cm":x90,
            "front_width_10_90_cm":x10-x90,
            "x50_delay_from_nominal_x0_plus_ct_cm":10+C_LIGHT*TLIM-x50,
            "x50_delay_from_aligned_face_plus_ct_cm":X0_FACE+C_LIGHT*TLIM-x50,
            "initial_face_flux_over_cE_upwind":float(initial_flux[initial_face]/(C_LIGHT*initial_left)),
            "initial_face_limiter_lambda_R":float(initial_r*(2+initial_r)/(initial_r*initial_r+3*initial_r+6)),
            "final_face_near_x50_flux_over_cE_left":float(final_flux[final_face]/(C_LIGHT*e[final_face-1])),
            "integrated_energy_erg_cm2":float(np.sum(e)*dx)},x,e


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grids",type=int,nargs="+",default=[128,512,1024,2048])
    p.add_argument("--courant",type=float,default=.05)
    p.add_argument("--archive-initial",type=Path)
    p.add_argument("--archive-n512-initial",type=Path)
    p.add_argument("--tol",type=float,default=1e-9)
    p.add_argument("--tag",default="")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result={"domain_cm":DOMAIN,"physical_step_face_cm":X0_FACE,
            "nominal_reported_x0_cm":10.,"tlim_s":TLIM,"cases":{}}
    if a.archive_initial:
        x,e,_=load(a.archive_initial)
        synthetic=np.where(x<X0_FACE,LEFT,RIGHT)
        result["archive_initial_sha256"]=hashlib.sha256(a.archive_initial.read_bytes()).hexdigest()
        result["N128_synthetic_initial_max_abs_difference_erg_cm3"]=float(np.max(np.abs(e-synthetic)))
        first=int(np.flatnonzero(e<.5)[0]);dx=float(np.median(np.diff(x)))
        result["N128_archived_first_dark_face_cm"]=float(x[first]-.5*dx)
    if a.archive_n512_initial:
        x,e,_=load(a.archive_n512_initial)
        synthetic=np.where(x<X0_FACE,LEFT,RIGHT)
        first=int(np.flatnonzero(e<.5)[0]);dx=float(np.median(np.diff(x)))
        result["N512_archive_initial_sha256"]=hashlib.sha256(a.archive_n512_initial.read_bytes()).hexdigest()
        result["N512_archived_first_dark_face_cm"]=float(x[first]-.5*dx)
        result["N512_archived_vs_consistent_face_differing_cells"]=int(np.sum(np.abs(e-synthetic)>.5))
    profiles={}
    for n in a.grids:
        row,x,e=solve(n,a.courant,a.tol)
        result["cases"][str(n)]=row
        profiles[str(n)]=(x,e)
        print(f"N{n}: cycles={row['cycles']} wall={row['wall_seconds']:.1f}s delay={row['x50_delay_from_nominal_x0_plus_ct_cm']:.6f}cm",flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    stem="streaming_nonlinear_refinement"+("_"+a.tag if a.tag else "")
    (a.out/(stem+".json")).write_text(json.dumps(result,indent=2)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    ns=np.array(sorted(a.grids))
    delays=[result["cases"][str(n)]["x50_delay_from_nominal_x0_plus_ct_cm"] for n in ns]
    aligned=[result["cases"][str(n)]["x50_delay_from_aligned_face_plus_ct_cm"] for n in ns]
    widths=[result["cases"][str(n)]["front_width_10_90_cm"] for n in ns]
    axes[0].plot(DOMAIN/ns,aligned,"o-",label="actual initial face+ct")
    axes[0].plot(DOMAIN/ns,delays,"s--",label="nominal x0+ct")
    axes[1].plot(DOMAIN/ns,widths,"o-")
    axes[0].set_ylabel("50% contour delay (cm)")
    axes[1].set_ylabel("10–90% front width (cm)")
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("cell width (cm)")
        ax.grid(alpha=.3)
    fig.savefig(a.out/(stem+".png"),dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
