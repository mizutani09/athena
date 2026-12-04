#!/usr/bin/env python3
"""Compare 3D thermal-wave N128 runs at dt, dt/2 and dt/4 on identical grids."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import A_RAD, history, shell_front, similarity, thermal_field  # noqa: E402
from analyze_thermal_cell_average import cell_average_front_shell, cell_average_reference  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for mode in ("base","half","quarter"):
        for kind in ("initial","final","history"):
            p.add_argument(f"--{mode}-{kind}",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    runs={};fields={};shells={}
    for mode in ("base","half","quarter"):
        ip=getattr(a,f"{mode}_initial")
        fp=getattr(a,f"{mode}_final")
        hp=getattr(a,f"{mode}_history")
        ini,fin,hst=thermal_field(ip),thermal_field(fp),history(hp)
        fronts=shell_front(fin["radius"],fin["volume"],fin["temperature"],fin["dx"])
        near=(fin["temperature"]>=5)&(fin["temperature"]<15)
        trad=np.maximum(fin["radiation"]/A_RAD,0)**.25
        runs[mode]={"initial_HDF_sha256":digest(ip),"final_HDF_sha256":digest(fp),
                    "history_sha256":digest(hp),"cycles":len(hst["all_E"])-1,
                    "time_s":fin["time"],"front_cm":fronts[0],
                    "near_front_abs_Tgas_minus_Trad_p95_K":float(np.quantile(abs(fin["temperature"][near]-trad[near]),.95)),
                    "initial_excess_energy_erg":float(hst["all_E"][0]),
                    "energy_relative_drift":float(hst["all_E"][-1]/hst["all_E"][0]-1)}
        fields[mode]=(ini,fin)
        shells[mode]=fronts[1:]
    base_i,base_f=fields["base"]
    for mode in ("half","quarter"):
        ini,fin=fields[mode]
        assert np.array_equal(base_i["temperature"],ini["temperature"])
        assert np.array_equal(base_i["radiation"],ini["radiation"])
        assert np.array_equal(base_f["radius"],fin["radius"])
        assert abs(base_f["time"]-fin["time"])<1e-12
    radius,volume,width=base_f["radius"],base_f["volume"],base_f["dx"]
    center=similarity(radius,1e-6+base_f["time"])[0]
    avg=cell_average_reference(a.base_final,5)
    avg_front_field=cell_average_front_shell(a.base_final,5)
    fcenter=shell_front(radius,volume,center,width)[0]
    favg=shell_front(radius,volume,avg_front_field,width)[0]
    den_c=np.sum(np.maximum(center-1,0)*volume)
    den_a=np.sum(np.maximum(avg-1,0)*volume)
    for mode,(_,fin) in fields.items():
        temp=fin["temperature"]
        runs[mode].update({
            "contrast_L1_to_center":float(np.sum(abs(temp-center)*volume)/den_c),
            "contrast_L1_to_cell_average_order5":float(np.sum(abs(temp-avg)*volume)/den_a),
            "front_residual_to_center_cm":float(runs[mode]["front_cm"]-fcenter),
            "front_residual_to_cell_average_order5_cm":float(runs[mode]["front_cm"]-favg)})
    d12=runs["half"]["front_cm"]-runs["base"]["front_cm"]
    d24=runs["quarter"]["front_cm"]-runs["half"]["front_cm"]
    den=np.sum(np.maximum(base_f["temperature"]-1,0)*volume)
    diff12=float(np.sum(abs(fields["half"][1]["temperature"]-base_f["temperature"])*volume)/den)
    diff24=float(np.sum(abs(fields["quarter"][1]["temperature"]-fields["half"][1]["temperature"])*volume)/den)
    ratio=d12/d24 if d24 else None
    p_est=math.log2(ratio) if ratio is not None and ratio>0 else None
    intercept_base_half=2*runs["half"]["front_cm"]-runs["base"]["front_cm"]
    intercept_half_quarter=2*runs["quarter"]["front_cm"]-runs["half"]["front_cm"]
    result={"same_initial_Tgas_and_Erad_HDF_values":True,"runs":runs,
            "reference_center_front_cm":float(fcenter),
            "reference_cell_average_order5_front_shell_cm":float(favg),
            "front_shift_half_minus_base_cm":float(d12),
            "front_shift_quarter_minus_half_cm":float(d24),
            "front_difference_ratio_d12_over_d24":None if ratio is None else float(ratio),
            "descriptive_front_order_from_three_steps":None if p_est is None else float(p_est),
            "first_order_zero_dt_front_from_base_half_cm":float(intercept_base_half),
            "first_order_zero_dt_front_from_half_quarter_cm":float(intercept_half_quarter),
            "zero_dt_extrapolation_pair_difference_cm":float(intercept_half_quarter-intercept_base_half),
            "zero_dt_front_residual_to_center_cm":float(intercept_half_quarter-fcenter),
            "zero_dt_front_residual_to_cell_average_order5_cm":float(intercept_half_quarter-favg),
            "Tgas_L1_half_minus_base":diff12,
            "Tgas_L1_quarter_minus_half":diff24,
            "Tgas_difference_ratio":diff12/diff24 if diff24 else None}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"thermal128_timestep_series_results.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,axes=plt.subplots(2,1,figsize=(8,6),constrained_layout=True)
    for mode,(r,t) in shells.items():
        axes[0].plot(r,t,label=mode)
    rr,tt=shell_front(radius,volume,avg_front_field,width)[1:]
    axes[0].plot(rr,tt,"k:",label="analytic cell means")
    base_shell=shells["base"][1]
    for mode in ("half","quarter"):
        r,t=shells[mode]
        axes[1].plot(r,t-base_shell,label=f"{mode} minus base")
    axes[1].axhline(0,color="gray",lw=.7)
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].axhline(10,color="gray",lw=.7)
    axes[0].set(xlim=(47,70),ylim=(0,30),ylabel="shell-mean Tgas (K)")
    axes[1].set(xlim=(45,70),xlabel="radius (cm)",ylabel="shell-mean ΔTgas (K)")
    fig.savefig(a.out/"thermal128_timestep_series.png",dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
