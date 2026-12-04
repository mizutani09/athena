#!/usr/bin/env python3
"""Compare the N128 thermal wave with center and conserved-cell-mean starts."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import history, shell_front, similarity, thermal_field  # noqa: E402
from analyze_thermal_cell_average import cell_average_front_shell, cell_average_reference  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for mode in ("center","average"):
        p.add_argument(f"--{mode}-initial",type=Path,required=True)
        p.add_argument(f"--{mode}-final",type=Path,required=True)
        p.add_argument(f"--{mode}-history",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data={}; rows={}; shells={}
    for mode in ("center","average"):
        initial_path=getattr(a,f"{mode}_initial")
        final_path=getattr(a,f"{mode}_final")
        hist_path=getattr(a,f"{mode}_history")
        initial=thermal_field(initial_path)
        final=thermal_field(final_path)
        hist=history(hist_path)
        assert len(hist["all_E"])==102
        data[mode]=(initial,final)
        front,rr,shell=shell_front(final["radius"],final["volume"],
                                   final["temperature"],final["dx"])
        shells[mode]=(rr,shell)
        rows[mode]={"initial_HDF_sha256":sha(initial_path),
                    "final_HDF_sha256":sha(final_path),"history_sha256":sha(hist_path),
                    "time_s":float(final["time"]),"front_cm":float(front),
                    "initial_excess_energy_erg":float(hist["all_E"][0]),
                    "final_excess_energy_erg":float(hist["all_E"][-1]),
                    "energy_relative_drift":float(hist["all_E"][-1]/hist["all_E"][0]-1)}
    ci,cf=data["center"];ai,af=data["average"]
    assert np.array_equal(cf["radius"],af["radius"])
    assert np.array_equal(ci["radius"],ai["radius"])
    radius,volume,width=cf["radius"],cf["volume"],cf["dx"]
    center=similarity(radius,1e-6+cf["time"])[0]
    avg3=cell_average_reference(a.center_final,3)
    avg5=cell_average_reference(a.center_final,5)
    avg5shell=cell_average_front_shell(a.center_final,5)
    center_front,ref_rr,center_shell=shell_front(radius,volume,center,width)
    avg3_front,_,avg3_shell=shell_front(radius,volume,avg3,width)
    avg5_front,_,avg5_shell=shell_front(radius,volume,avg5shell,width)
    den_center=np.sum(np.maximum(center-1,0)*volume)
    den_avg=np.sum(np.maximum(avg3-1,0)*volume)
    den_avg5=np.sum(np.maximum(avg5-1,0)*volume)
    for mode,(_,final) in data.items():
        q=rows[mode];temp=final["temperature"]
        q["contrast_L1_to_center"]=float(np.sum(abs(temp-center)*volume)/den_center)
        q["contrast_L1_to_cell_average_order3"]=float(np.sum(abs(temp-avg3)*volume)/den_avg)
        q["contrast_L1_to_cell_average_order5"]=float(np.sum(abs(temp-avg5)*volume)/den_avg5)
        q["front_residual_to_center_cm"]=float(q["front_cm"]-center_front)
        q["front_residual_to_cell_average_order5_cm"]=float(q["front_cm"]-avg5_front)
    initial_den=np.sum(np.maximum(ci["temperature"]-1,0)*ci["volume"])
    result={"runs":rows,
            "initial_center_to_average_contrast_L1":float(np.sum(abs(ci["temperature"]-ai["temperature"])*ci["volume"])/initial_den),
            "initial_energy_ratio_average_over_center":float(rows["average"]["initial_excess_energy_erg"]/rows["center"]["initial_excess_energy_erg"]),
            "final_profile_change_L1_to_center":float(np.sum(abs(cf["temperature"]-af["temperature"])*volume)/np.sum(np.maximum(cf["temperature"]-1,0)*volume)),
            "initialization_effect_on_front_cm":float(rows["average"]["front_cm"]-rows["center"]["front_cm"]),
            "reference_center_front_cm":float(center_front),
            "reference_cell_average_order3_front_cm":float(avg3_front),
            "reference_cell_average_order5_front_shell_cm":float(avg5_front),
            "reference_quadrature_order3_to_order5_contrast_L1":float(np.sum(abs(avg5-avg3)*volume)/den_avg5)}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"thermal128_initial_ab_results.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(8,4.6),constrained_layout=True)
    for mode,(rr,shell) in shells.items():ax.plot(rr,shell,label=f"{mode} start")
    ax.plot(ref_rr,center_shell,"k--",label="analytic center samples")
    ax.plot(ref_rr,avg5_shell,"k:",label="analytic cell means (order 5 on front shell)")
    ax.axhline(10,color="gray",lw=.7)
    ax.set(xlim=(47,70),ylim=(0,30),xlabel="radius (cm)",
           ylabel="shell-mean gas temperature (K)")
    ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.savefig(a.out/"thermal128_initial_ab.png",dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
