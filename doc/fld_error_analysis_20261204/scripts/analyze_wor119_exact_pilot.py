#!/usr/bin/env python3
"""Check the frozen-source original-layout first segment against thin and archive."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

from analyze_wor119_thin_full import read


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exact",type=Path,required=True)
    p.add_argument("--thin",type=Path,required=True)
    p.add_argument("--old-full",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data={k:read(v) for k,v in {"candidate_exact":a.exact,
                                "candidate_thin":a.thin,"old_full":a.old_full}.items()}
    reference=data["candidate_exact"]
    rows={}
    for key,d in data.items():
        x=d["x"];near=(x>.48)&(x<.58)
        fit=minimize_scalar(lambda shift:np.mean((d["rho"][near]-np.interp(
            x[near]-shift,reference["x"],reference["rho"]))**2),
            bounds=(-.001,.001),method="bounded",options={"xatol":1e-10})
        rr=np.interp(x,reference["x"],reference["rho"])
        vr=np.interp(x,reference["x"],reference["vel"])
        rows[key]={"file":d["file"],"sha256":d["sha256"],"time_code":d["time"],
                   "density_mean_abs_difference_all_from_exact":float(np.mean(abs(d["rho"]-rr))),
                   "velocity_mean_abs_difference_all_from_exact":float(np.mean(abs(d["vel"]-vr))),
                   "near_density_mean_abs_difference_raw":float(np.mean(abs(d["rho"][near]-rr[near]))),
                   "near_velocity_mean_abs_difference_raw":float(np.mean(abs(d["vel"][near]-vr[near]))),
                   "density_phase_fit_shift_code":float(fit.x),
                   "near_density_mean_abs_difference_fitted":float(np.mean(abs(d["rho"][near]-np.interp(x[near]-fit.x,reference["x"],reference["rho"])))),
                   "near_velocity_mean_abs_difference_fitted":float(np.mean(abs(d["vel"][near]-np.interp(x[near]-fit.x,reference["x"],reference["vel"]))))}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"wor119_exact_pilot_results.json").write_text(json.dumps(rows,indent=2)+"\n")
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    for key,d in data.items():
        axes[0].plot(d["x"],d["rho"],label=key)
        axes[1].plot(d["x"],d["vel"],label=key)
    axes[0].set_ylabel("density (code units)")
    axes[1].set_ylabel("velocity (code units)")
    axes[1].set_xlabel("x (code units)")
    axes[1].set_xlim(.46,.60)
    axes[0].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.25)
    fig.savefig(a.out/"wor119_exact_pilot.png",dpi=180)
    print(json.dumps(rows,indent=2))


if __name__=="__main__":main()
