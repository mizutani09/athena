#!/usr/bin/env python3
"""Independent spherical LTE diffusion control for the thermal-wave 1 K floor."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import A_RAD,C_LIGHT  # noqa: E402


CV=.05
T0=1e-6
T1=1.1e-6
ENERGY=3e7


def coefficients():
    m,dim,chi=2.5,3.,1e-3
    beta=1/(dim*m+2)
    alpha=dim*beta
    diff=4*A_RAD*C_LIGHT/(3*chi*CV)
    b=m*beta/(2*diff)
    integ=.5*math.gamma(1.5)*math.gamma(1+1/m)/math.gamma(2.5+1/m)
    a=((ENERGY/CV)*b**1.5/(4*math.pi*integ))**(1/(1/m+1.5))
    k=(2/7)*diff
    return a,b,alpha,beta,k


def reference(edges,time,floor):
    a,b,alpha,beta,_=coefficients()
    r_support=math.sqrt(a/b)*time**beta
    r_cut=math.sqrt((a-time**(2.5*alpha))/b)*time**beta if floor else r_support
    def raw(r):
        return time**(-alpha)*max(a-b*r*r*time**(-2*beta),0)**.4
    avg=np.zeros(len(edges)-1)
    for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        volume=(hi**3-lo**3)/3
        if lo>=r_cut:
            avg[i]=1. if floor else 0.
        else:
            upper=min(hi,r_cut)
            val=quad(lambda r:raw(r)*r*r,lo,upper,epsabs=1e-8,epsrel=1e-11)[0]
            if floor and hi>r_cut:
                val+=(hi**3-r_cut**3)/3
            avg[i]=val/volume
    return avg


def residual_and_bands(temp,old,dt,vol,face_area,width,k):
    n=len(temp)
    u=temp**3.5
    derivative=3.5*temp**2.5
    face_factor=dt*k*face_area[1:-1]/width
    flux=face_factor*(u[1:]-u[:-1])
    res=temp-old
    res[:-1]-=flux/vol[:-1]
    res[1:]+=flux/vol[1:]
    lower=np.zeros(n); upper=np.zeros(n)
    lower[1:]=-face_factor*derivative[:-1]/vol[1:]
    upper[:-1]=-face_factor*derivative[1:]/vol[:-1]
    diag=np.ones(n)
    diag[:-1]+=face_factor*derivative[:-1]/vol[:-1]
    diag[1:]+=face_factor*derivative[1:]/vol[1:]
    ab=np.zeros((3,n))
    ab[0,1:]=upper[:-1]
    ab[1]=diag
    ab[2,:-1]=lower[1:]
    return res,ab


def evolve(initial,edges,dt,nstep):
    a,b,alpha,beta,k=coefficients()
    del a,b,alpha,beta
    width=float(edges[1]-edges[0])
    vol=(edges[1:]**3-edges[:-1]**3)/3
    area=edges**2
    temp=initial.copy()
    total_iters=0
    worst_res=0.
    for _ in range(nstep):
        old=temp.copy()
        for iteration in range(30):
            res,ab=residual_and_bands(temp,old,dt,vol,area,width,k)
            norm=float(np.max(abs(res)))
            if norm<1e-8:
                worst_res=max(worst_res,norm)
                total_iters+=iteration
                break
            delta=solve_banded((1,1),ab,-res,overwrite_ab=True,check_finite=False)
            lam=1.
            neg=delta<0
            if np.any(neg):
                lam=min(lam,float(.9*np.min(-temp[neg]/delta[neg])))
            if lam<=0:
                raise RuntimeError("nonpositive Newton damping")
            for _ls in range(20):
                trial=temp+lam*delta
                if np.all(trial>=0):
                    trial_res,_=residual_and_bands(trial,old,dt,vol,area,width,k)
                    if np.max(abs(trial_res))<norm:
                        temp=trial
                        break
                lam*=.5
            else:
                raise RuntimeError(f"Newton line search failed: norm={norm}")
        else:
            raise RuntimeError("Newton iteration limit")
    weighted=lambda t:float(4*math.pi*CV*np.sum((t-initial[-1])*vol))
    return temp,{"newton_total_iterations":total_iters,
                 "maximum_accepted_newton_residual_K":worst_res,
                 "gas_excess_energy_initial_erg":weighted(initial),
                 "gas_excess_energy_final_erg":weighted(temp),
                 "energy_relative_drift":weighted(temp)/weighted(initial)-1}


def one_case(width,dt,out,stem):
    edges=np.arange(0,100+width/2,width)
    nstep=round((T1-T0)/dt)
    actual_dt=(T1-T0)/nstep
    zero0=reference(edges,T0,False)
    floor0=reference(edges,T0,True)
    zero1,zero_log=evolve(zero0,edges,actual_dt,nstep)
    floor1,floor_log=evolve(floor0,edges,actual_dt,nstep)
    zero_ref=reference(edges,T1,False)
    floor_ref=reference(edges,T1,True)
    vol=4*math.pi*(edges[1:]**3-edges[:-1]**3)/3
    # Match the 3D Athena audit: normalize by the analytic gas-temperature
    # contrast above its 1 K floor, integrated over volume.
    normalizer=float(np.sum((floor_ref-1.)*vol))
    l1=lambda x,y:float(np.sum(abs(x-y)*vol)/normalizer)
    radius=(edges[1:]**4-edges[:-1]**4)/(4*(edges[1:]**3-edges[:-1]**3)/3)
    metrics={"dr_cm":width,"dt_s":actual_dt,"steps":nstep,
             "zero_background":zero_log,"one_kelvin_background":floor_log,
             "zero_numerical_to_similarity_L1":l1(zero1,zero_ref),
             "floor_numerical_to_clipped_similarity_L1":l1(floor1,floor_ref),
             "floor_minus_clipped_zero_numerical_L1_initial":l1(floor0,np.maximum(zero0,1)),
             "floor_minus_clipped_zero_numerical_L1_final":l1(floor1,np.maximum(zero1,1)),
             "floor_minus_clipped_zero_analytic_L1_final":l1(floor_ref,np.maximum(zero_ref,1))}
    np.savez_compressed(out/f"{stem}_dr{width:g}.npz",radius_cm=radius,
                        zero_numeric=zero1,floor_numeric=floor1,
                        zero_reference=zero_ref,floor_reference=floor_ref)
    return metrics,radius,zero1,floor1,zero_ref,floor_ref


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dr",type=float,nargs="+",default=[.2,.1,.05])
    p.add_argument("--dt",type=float,default=1e-9)
    p.add_argument("--stem",default="thermal_radial_ambient_control")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows={}
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    for width in a.dr:
        metrics,r,zero,floor,zref,fref=one_case(width,a.dt,a.out,a.stem)
        rows[str(width)]=metrics
        axes[0].plot(r,floor-fref,label=f"1 K minus clipped ref, dr={width:g}")
        axes[1].plot(r,floor-np.maximum(zero,1),label=f"1 K minus clipped 0 K, dr={width:g}")
    for ax in axes:
        ax.axhline(0,color="black",lw=.7)
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
        ax.set_xlim(52,60)
    axes[0].set_ylabel("LTE control residual (K)")
    axes[1].set(xlabel="radius (cm)",ylabel="ambient effect (K)")
    fig.savefig(a.out/f"{a.stem}.png",dpi=180)
    (a.out/f"{a.stem}_results.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(rows,indent=2))


if __name__=="__main__":main()
