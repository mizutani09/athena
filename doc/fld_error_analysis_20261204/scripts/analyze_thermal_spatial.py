#!/usr/bin/env python3
"""Compare matched-grid analytic front and profile from N32 to N256."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import A_RAD,history,shell_front,similarity,thermal_field


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(path,n):
    field=sorted(path.glob("*.full3d.*.athdf"))[-1]
    hst=next(path.glob("*.hst"))
    d=thermal_field(field)
    t,rad,r,v=(d[k] for k in ("temperature","radiation","radius","volume"))
    ref,continuum=similarity(r,1e-6+d["time"])
    front,rr,shell=shell_front(r,v,t,d["dx"])
    sampled,_,shell_ref=shell_front(r,v,ref,d["dx"])
    near=(t>=5)&(t<15);trad=np.maximum(rad/A_RAD,0)**.25
    h=history(hst);e=h["all_E"]
    # In the 3D m=5/2 similarity law, R scales as E^(5/19) and temperature
    # amplitude as E^(4/19). Estimate how center-sampled initialization's
    # discrete excess energy moves the 10 K contour at this same grid.
    energy_ratio=float(e[0]/3e7)
    radius_scale=energy_ratio**(5/19)
    temp_scale=energy_ratio**(4/19)
    ref_scaled,_=similarity(r/radius_scale,1e-6+d["time"])
    ref_energy=np.where(ref_scaled>1,np.maximum(temp_scale*ref_scaled,1),1)
    sampled_energy,_,_=shell_front(r,v,ref_energy,d["dx"])
    return {"n":n,"path":str(path),"field":str(field),"field_sha256":sha(field),
            "history_sha256":sha(hst),"time_s":d["time"],"dx_cm":d["dx"],
            "front_cm":front,"sampled_analytic_front_cm":sampled,
            "continuum_analytic_front_cm":continuum,
            "estimator_bias_cm":sampled-continuum,"evolution_residual_cm":front-sampled,
            "initial_excess_energy_erg":float(e[0]),
            "initial_energy_ratio_to_nominal":energy_ratio,
            "energy_adjusted_sampled_front_cm":sampled_energy,
            "initial_energy_projection_front_effect_cm":sampled_energy-sampled,
            "residual_after_initial_energy_adjustment_cm":front-sampled_energy,
            "contrast_L1":float(np.sum(np.abs(t-ref)*v)/np.sum(np.maximum(ref-1,0)*v)),
            "near_front_Tgas_Trad_p95_K":float(np.quantile(np.abs(t[near]-trad[near]),.95)),
            "energy_relative_drift":float((e[-1]-e[0])/e[0])},(rr,shell,shell_ref)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    paths={32:a.runs/"thermal32_baseline",64:a.runs/"thermal64_ghost_only_trial_full",
           128:a.runs/"thermal128_fixed_355933"}
    extra=sorted(a.runs.glob("thermal256_fixed_*/thermal256_fixed.full3d.00001.athdf"))
    if extra:paths[256]=extra[-1].parent
    data={};shells={}
    for n,path in paths.items():data[str(n)],shells[n]=evaluate(path,n)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"thermal_spatial_results.json").write_text(json.dumps(data,indent=2)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    nn=np.array(sorted(paths));dx=np.array([data[str(n)]["dx_cm"] for n in nn])
    residual=np.array([data[str(n)]["evolution_residual_cm"] for n in nn])
    l1=np.array([data[str(n)]["contrast_L1"] for n in nn])
    axes[0].plot(dx,residual,"o-",label="nominal similarity energy")
    adjusted=np.array([data[str(n)]["residual_after_initial_energy_adjustment_cm"] for n in nn])
    axes[0].plot(dx,adjusted,"s--",label="measured initial excess energy")
    axes[0].legend(fontsize=8)
    axes[0].set_xlabel("Cell width (cm)");axes[0].set_ylabel("Matched-grid front residual (cm)")
    axes[1].plot(dx,l1,"o-")
    axes[1].set_xlabel("Cell width (cm)");axes[1].set_ylabel("Contrast L1")
    for ax,y in zip(axes,(residual,l1)):
        for n,x,val in zip(nn,dx,y):ax.annotate(f"N{n}",(x,val),xytext=(4,4),textcoords="offset points")
        ax.grid(alpha=.25)
    fig.savefig(a.out/"thermal_spatial_convergence.png",dpi=180)
    fig,ax=plt.subplots(figsize=(8,4.7),constrained_layout=True)
    for n,(rr,tt,ref) in shells.items():ax.plot(rr,tt,label=f"N{n} numerical")
    rr,_,ref=shells[max(paths)];ax.plot(rr,ref,"k--",label="analytic sampled on finest grid")
    ax.set_xlim(43,72);ax.set_ylim(0,30)
    ax.set_xlabel("radius (cm)");ax.set_ylabel("Shell mean gas temperature (K)")
    ax.legend(fontsize=7)
    fig.savefig(a.out/"thermal_spatial_profiles.png",dpi=180)
    print(json.dumps(data,indent=2))


if __name__=="__main__":main()
