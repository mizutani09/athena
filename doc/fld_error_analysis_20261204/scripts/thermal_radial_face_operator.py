#!/usr/bin/env python3
"""Spherical LTE control comparing conservative and Athena-like face stencils."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_banded

from thermal_radial_ambient_control import A_RAD,C_LIGHT,CV,T0,T1,coefficients,reference,evolve


def face_flux_and_derivatives(left,right,opacity_floor):
    """(T_R^4-T_L^4)/[0.5(sqrt(T_L)+sqrt(T_R))] and its derivatives."""
    raw_sl=np.sqrt(left); raw_sr=np.sqrt(right)
    floor_s=opacity_floor/1e-3
    sl=np.maximum(raw_sl,floor_s); sr=np.maximum(raw_sr,floor_s)
    dsl=np.where(raw_sl>floor_s,.5/raw_sl,0.)
    dsr=np.where(raw_sr>floor_s,.5/raw_sr,0.)
    sig=.5*(sl+sr)
    e=right**4-left**4
    q=e/sig
    dq_left=-4*left**3/sig-e*.5*dsl/sig**2
    dq_right=4*right**3/sig-e*.5*dsr/sig**2
    return q,dq_left,dq_right


def face_residual(temp,old,dt,vol,area,width,opacity_floor):
    n=len(temp)
    # At every tested resolution sigma_R < Howell-Greenough cap, so the
    # frozen Athena face rule reduces exactly to arithmetic mean opacity.
    g=A_RAD*C_LIGHT/(3*1e-3*CV)
    factor=dt*g*area[1:-1]/width
    q,dleft,dright=face_flux_and_derivatives(temp[:-1],temp[1:],opacity_floor)
    flux=factor*q
    res=temp-old
    res[:-1]-=flux/vol[:-1]
    res[1:]+=flux/vol[1:]
    lower=np.zeros(n); upper=np.zeros(n)
    lower[1:]=factor*dleft/vol[1:]
    upper[:-1]=-factor*dright/vol[:-1]
    diag=np.ones(n)
    diag[:-1]-=factor*dleft/vol[:-1]
    diag[1:]+=factor*dright/vol[1:]
    ab=np.zeros((3,n))
    ab[0,1:]=upper[:-1]; ab[1]=diag; ab[2,:-1]=lower[1:]
    return res,ab


def evolve_face(initial,edges,dt,nstep,opacity_floor=0.):
    width=edges[1]-edges[0]
    vol=(edges[1:]**3-edges[:-1]**3)/3
    area=edges**2
    temp=initial.copy()
    total_iters=0; worst=0.
    for _ in range(nstep):
        old=temp.copy()
        for iteration in range(30):
            res,ab=face_residual(temp,old,dt,vol,area,width,opacity_floor)
            norm=float(np.max(np.abs(res)))
            if norm<1e-8:
                total_iters+=iteration; worst=max(worst,norm)
                break
            delta=solve_banded((1,1),ab,-res,overwrite_ab=True,check_finite=False)
            lam=1.
            neg=delta<0
            if np.any(neg):lam=min(lam,float(.9*np.min(-temp[neg]/delta[neg])))
            for _line in range(20):
                trial=temp+lam*delta
                if np.all(trial>0):
                    trial_res,_=face_residual(trial,old,dt,vol,area,width,opacity_floor)
                    if np.max(np.abs(trial_res))<norm:
                        temp=trial; break
                lam*=.5
            else:raise RuntimeError(f"Newton line search failed: norm={norm}")
        else:raise RuntimeError("Newton iteration limit")
    energy=lambda x:float(4*math.pi*CV*np.sum((x-1.)*vol))
    return temp,{"newton_total_iterations":total_iters,
                 "maximum_accepted_newton_residual_K":worst,
                 "gas_excess_energy_initial_erg":energy(initial),
                 "gas_excess_energy_final_erg":energy(temp),
                 "energy_relative_drift":energy(temp)/energy(initial)-1}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dr",type=float,nargs="+",default=[6.25,3.125,1.5625,.78125])
    p.add_argument("--dt",type=float,default=1e-9)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stem",default="thermal_radial_face_operator")
    p.add_argument("--sigma-floor",type=float,default=0.,
                   help="Rosseland opacity floor in cm^-1; default is none")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows={}
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    for width in a.dr:
        edges=np.arange(0,100+width/2,width)
        assert np.isclose(edges[-1],100.)
        nstep=round((T1-T0)/a.dt)
        dt=(T1-T0)/nstep
        initial=reference(edges,T0,True)
        ref=reference(edges,T1,True)
        conservative,conservative_log=evolve(initial,edges,dt,nstep)
        face,face_log=evolve_face(initial,edges,dt,nstep,a.sigma_floor)
        vol=4*math.pi*(edges[1:]**3-edges[:-1]**3)/3
        den=float(np.sum((ref-1.)*vol))
        l1=lambda x,y:float(np.sum(np.abs(x-y)*vol)/den)
        diff=face-conservative
        radius=(edges[1:]**4-edges[:-1]**4)/(4*(edges[1:]**3-edges[:-1]**3)/3)
        sigma=max(a.sigma_floor,.001*np.sqrt(max(float(face.max()),float(initial.max()))))
        cap=4/(3*width)
        assert sigma<cap,(width,sigma,cap)
        rows[str(width)]={"dr_cm":width,"dt_s":dt,"steps":nstep,
                          "rosseland_opacity_floor_cm_inv":a.sigma_floor,
                          "maximum_sigma_R_cm_inv":sigma,"minimum_face_cap_cm_inv":cap,
                          "conservative":conservative_log,"athena_like_face":face_log,
                          "conservative_to_clipped_similarity_L1":l1(conservative,ref),
                          "athena_like_face_to_clipped_similarity_L1":l1(face,ref),
                          "athena_like_minus_conservative_L1":l1(face,conservative),
                          "signed_integrated_difference_K_cm3":float(np.sum(diff*vol)),
                          "maximum_pointwise_difference_K":float(np.max(np.abs(diff)))}
        np.savez_compressed(a.out/f"{a.stem}_dr{width:g}.npz",radius_cm=radius,
                            initial=initial,reference=ref,conservative=conservative,
                            athena_like_face=face)
        axes[0].plot(radius,face-ref,label=f"dr={width:g}")
        axes[1].plot(radius,diff,label=f"dr={width:g}")
    for ax in axes:
        ax.axhline(0,color="black",lw=.7)
        ax.grid(alpha=.25);ax.legend(fontsize=8);ax.set_xlim(45,65)
    axes[0].set_ylabel("face stencil minus clipped ref (K)")
    axes[1].set(xlabel="radius (cm)",ylabel="face minus T^3.5 stencil (K)")
    fig.savefig(a.out/f"{a.stem}.png",dpi=180)
    (a.out/f"{a.stem}_results.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(rows,indent=2))


if __name__=="__main__":main()
