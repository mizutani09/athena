#!/usr/bin/env python3
"""Track when the historical task graph creates the right-shock velocity structure."""
import argparse
import hashlib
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
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--old-full",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=[]
    for index in range(11):
        name=f"wor119_fld_thin8_baseline.prim_x_slice.{index:05d}.athdf"
        data={mode:read(a.runs/mode/name) for mode in ("candidate","old","schedule_all")}
        if a.old_full:
            data["old_full"]=read(a.old_full/f"shock_fld_n1024_full.prim_x_slice.{index:05d}.athdf")
        base=data["candidate"]
        x=base["x"];v=base["vel"]
        zone=(x>.48)&(x<.85)
        indices=np.flatnonzero(zone)
        shock_i=indices[np.argmin(np.diff(v)[indices])]
        shock_x=float((x[shock_i]+x[shock_i+1])/2)
        near=(x>shock_x-.06)&(x<shock_x+.03)
        assert near.any()
        case={"index":index,"time_code":base["time"],"candidate_shock_x":shock_x,
              "window":[shock_x-.06,shock_x+.03],"HDF_sha256":{}}
        for mode,d in data.items():
            assert abs(d["time"]-base["time"])<5e-6
            case["HDF_sha256"][mode]=d["sha256"]
            case[f"{mode}_time_minus_candidate_code"]=d["time"]-base["time"]
            if mode=="candidate":continue
            fit=minimize_scalar(lambda shift:np.mean((d["rho"][near]-np.interp(
                x[near]-shift,x,base["rho"]))**2),bounds=(-.005,.005),
                method="bounded",options={"xatol":1e-8})
            case[f"{mode}_local_velocity_L1_to_candidate"]=float(np.mean(abs(d["vel"][near]-v[near])))
            case[f"{mode}_local_velocity_L1_to_candidate_phase_fitted"]=float(np.mean(abs(
                d["vel"][near]-np.interp(x[near]-fit.x,x,v))))
            case[f"{mode}_whole_velocity_L1_to_candidate"]=float(np.mean(abs(d["vel"]-v)))
            case[f"{mode}_density_phase_shift_to_candidate"]=float(fit.x)
        case["schedule_all_local_velocity_L1_to_old"]=float(np.mean(abs(
            data["schedule_all"]["vel"][near]-data["old"]["vel"][near])))
        if a.old_full:
            case["old_full_local_velocity_L1_to_old_thin"]=float(np.mean(abs(
                data["old_full"]["vel"][near]-data["old"]["vel"][near])))
        rows.append(case)
    result={"cases":rows,"note":"The shock window tracks the steepest candidate velocity drop and spans -0.06/+0.03 code lengths."}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"wor119_thin_time_series_results.json").write_text(json.dumps(result,indent=2)+"\n")
    t=np.array([r["time_code"] for r in rows])
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    modes=("old","schedule_all")+(("old_full",) if a.old_full else ())
    for mode in modes:
        axes[0].plot(t,[r[f"{mode}_local_velocity_L1_to_candidate"] for r in rows],
                     "o-",label=mode+" minus candidate")
        axes[1].plot(t,[r[f"{mode}_local_velocity_L1_to_candidate_phase_fitted"] for r in rows],
                     "o-",label=mode+" minus candidate")
    axes[0].plot(t,[r["schedule_all_local_velocity_L1_to_old"] for r in rows],
                 "s--",label="schedule all minus old")
    if a.old_full:
        axes[0].plot(t,[r["old_full_local_velocity_L1_to_old_thin"] for r in rows],
                     "d--",label="old full minus old thin")
    axes[0].set_ylabel("local velocity mean absolute difference")
    axes[1].set_ylabel("difference after density phase fit")
    for ax in axes:
        ax.set_xlabel("time (code units)")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.savefig(a.out/"wor119_thin_time_series.png",dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
