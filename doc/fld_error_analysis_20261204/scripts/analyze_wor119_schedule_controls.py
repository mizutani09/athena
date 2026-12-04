#!/usr/bin/env python3
"""Compare old, frozen, and isolated RK-dependency N1024 thin shock profiles."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
import numpy as np
from scipy.optimize import minimize_scalar

from analyze_wor119_thin_full import read


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("candidate","old","schedule_all","rad_eos"):
        parser.add_argument("--"+name.replace("_","-"),type=Path,required=True)
    parser.add_argument("--send-only",type=Path)
    parser.add_argument("--time-label",default="t050")
    parser.add_argument("--window",type=float,nargs=2,default=(.59,.69))
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    paths={"candidate":a.candidate,"old":a.old,"schedule_all":a.schedule_all,
           "RadEoS_N4096":a.rad_eos}
    if a.send_only:paths["send_only"]=a.send_only
    data={k:read(v) for k,v in paths.items()}
    baseline=data["candidate"]
    ref=data["RadEoS_N4096"]
    assert all(abs(d["time"]-baseline["time"])<1e-6 for d in data.values() if d is not ref)
    rows={}
    for name,d in data.items():
        x=d["x"];near=(x>a.window[0])&(x<a.window[1])
        v=d["vel"]
        vc=np.interp(x,baseline["x"],baseline["vel"])
        vr=np.interp(x,ref["x"],ref["vel"])
        rr=np.interp(x,ref["x"],ref["rho"])
        vo=np.interp(x,data["old"]["x"],data["old"]["vel"])
        fit=minimize_scalar(lambda shift:np.mean((d["rho"][near]-np.interp(
            x[near]-shift,baseline["x"],baseline["rho"]))**2),
            bounds=(-.005,.005),method="bounded",options={"xatol":1e-8})
        vcf=np.interp(x-fit.x,baseline["x"],baseline["vel"])
        rows[name]={"file":d["file"],"sha256":d["sha256"],"time_code":d["time"],
                    "local_velocity_L1_to_candidate":float(np.mean(abs(v[near]-vc[near]))),
                    "local_velocity_L1_to_old":float(np.mean(abs(v[near]-vo[near]))),
                    "local_velocity_L1_to_RadEoS":float(np.mean(abs(v[near]-vr[near]))),
                    "global_velocity_relative_L1_to_RadEoS":float(np.mean(abs(v-vr))/np.mean(abs(vr))),
                    "global_density_relative_L1_to_RadEoS":float(np.mean(abs(d["rho"]-rr))/np.mean(abs(rr))),
                    "density_phase_fit_to_candidate":float(fit.x),
                    "local_velocity_L1_to_phase_fitted_candidate":float(np.mean(abs(v[near]-vcf[near])))}
    result={"window_code":list(a.window),"cases":rows}
    if a.send_only:
        with h5py.File(a.schedule_all) as left, h5py.File(a.send_only) as right:
            names=sorted(left.keys())
            result["send_only_equals_schedule_all_HDF_datasets"] = bool(
                names == sorted(right.keys()) and
                all(np.array_equal(left[name][()],right[name][()]) for name in names))
            result["compared_HDF_datasets"] = names
    a.out.mkdir(parents=True,exist_ok=True)
    stem=f"wor119_schedule_controls_{a.time_label}"
    (a.out/f"{stem}.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    for name,d in data.items():
        if name=="RadEoS_N4096":continue
        x=d["x"];v=d["vel"]
        vc=np.interp(x,baseline["x"],baseline["vel"])
        axes[0].plot(x,v,label=name)
        axes[1].plot(x,v-vc,label=name)
    axes[0].set_ylabel("velocity (code units)")
    axes[1].set_ylabel("velocity minus frozen candidate")
    axes[1].set_xlabel("x (code units)")
    axes[1].set_xlim(a.window[0]-.04,a.window[1]+.04)
    axes[1].axhline(0,color="black",lw=.7)
    axes[0].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.25)
    fig.savefig(a.out/f"{stem}.png",dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
