#!/usr/bin/env python3
"""Compare same-grid Rad EoS and FLD late shock at equal CFL."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from wor119_saved_shock_phase_audit_20261204 import profile


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def data(path):
    file=next(path.glob("*.prim_x_slice.00020.athdf"))
    time,x,rho=profile(file,"rho")
    _,_,vel=profile(file,"vel1")
    return {"file":file,"time":time,"x":x,"rho":rho,"velocity":vel}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    paths={"reference_N4096":a.archive/"reference/cases/r4096/output",
           "RadEoS_N1024_CFL0p3":a.runs/"shock_reference_1024_new/output",
           "RadEoS_N1024_CFL0p03":a.runs/"shock_reference_1024_cfl003/output",
           "FLD_N1024_CFL0p03":a.archive/"fld/cases/n1024/output",
           "FLD_N512_CFL0p03":a.archive/"fld/cases/n512/output"}
    cases={key:data(path) for key,path in paths.items()}
    ref=cases["reference_N4096"]
    result={"reference":str(ref["file"]),"cases":{}}
    fig,axes=plt.subplots(2,1,figsize=(8,7),sharex=True,constrained_layout=True)
    for key,d in cases.items():
        x,rho,vel=d["x"],d["rho"],d["velocity"]
        near=(x>.72)&(x<.81)
        vref=np.interp(x,ref["x"],ref["velocity"])
        fit=minimize_scalar(lambda shift:np.mean((rho[near]-np.interp(
            x[near]-shift,ref["x"],ref["rho"]))**2),
            bounds=(-.005,.005),method="bounded",options={"xatol":1e-8})
        shifted=np.interp(x-fit.x,ref["x"],ref["velocity"])
        result["cases"][key]={"file":str(d["file"]),"sha256":sha(d["file"]),
                              "n":len(x),"time_code":d["time"],
                              "velocity_at_x0p78":float(np.interp(.78,x,vel)),
                              "local_velocity_L1_code":float(np.mean(np.abs(vel[near]-vref[near]))),
                              "all_velocity_L1_code":float(np.mean(np.abs(vel-vref))),
                              "density_fitted_shift_code":float(fit.x),
                              "local_velocity_L1_after_density_shift_code":
                                  float(np.mean(np.abs(vel[near]-shifted[near])))}
        axes[0].plot(x,vel,label=key.replace('_',' '),lw=1.5 if key!="reference_N4096" else 2)
        axes[1].plot(x,vel-vref,label=key.replace('_',' '),lw=1.4)
    axes[0].set_ylabel("Velocity (code units)");axes[0].legend(fontsize=7)
    axes[1].set_ylabel("Velocity minus N4096 reference")
    axes[1].set_xlabel("x (code units)");axes[1].axhline(0,color="black",lw=.7)
    axes[1].set_xlim(.72,.81)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"wor119_radeos1024_control.json").write_text(json.dumps(result,indent=2)+"\n")
    fig.savefig(a.out/"wor119_radeos1024_control.png",dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
