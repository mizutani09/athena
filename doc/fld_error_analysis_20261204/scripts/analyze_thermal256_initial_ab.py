#!/usr/bin/env python3
"""Compare N256 center and FV-averaged thermal-wave initial states."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import history, shell_front, similarity, thermal_field  # noqa: E402
from analyze_thermal_cell_average import cell_average_front_shell, cell_average_reference  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for mode in ("center","average"):
        for kind in ("initial","final","history"):
            p.add_argument(f"--{mode}-{kind}",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    fields={}; rows={}; profiles={}
    for mode in ("center","average"):
        ip=getattr(a,f"{mode}_initial")
        fp=getattr(a,f"{mode}_final")
        hp=getattr(a,f"{mode}_history")
        ini,fin=thermal_field(ip),thermal_field(fp)
        hist=history(hp)
        assert len(hist["all_E"])==102
        fields[mode]=(ini,fin)
        front,rr,shell=shell_front(fin["radius"],fin["volume"],
                                   fin["temperature"],fin["dx"])
        profiles[mode]=(rr,shell)
        rows[mode]={"initial_HDF_sha256":digest(ip),"final_HDF_sha256":digest(fp),
                    "history_sha256":digest(hp),"time_s":float(fin["time"]),
                    "front_cm":float(front),
                    "initial_excess_energy_erg":float(hist["all_E"][0]),
                    "final_excess_energy_erg":float(hist["all_E"][-1]),
                    "energy_relative_drift":float(hist["all_E"][-1]/hist["all_E"][0]-1)}
    ci,cf=fields["center"];ai,af=fields["average"]
    assert np.array_equal(ci["radius"],ai["radius"])
    assert np.array_equal(cf["radius"],af["radius"])
    radius,volume,width=cf["radius"],cf["volume"],cf["dx"]
    center=similarity(radius,1e-6+cf["time"])[0]
    avg3=cell_average_reference(a.center_final,3)
    avg7shell=cell_average_front_shell(a.center_final,7)
    fc,rr,sc=shell_front(radius,volume,center,width)
    fa3,_,_=shell_front(radius,volume,avg3,width)
    fa7,_,sa7=shell_front(radius,volume,avg7shell,width)
    den_c=np.sum(np.maximum(center-1,0)*volume)
    den_a=np.sum(np.maximum(avg3-1,0)*volume)
    for mode,(_,fin) in fields.items():
        temp=fin["temperature"]
        rows[mode]["contrast_L1_to_center"]=float(np.sum(abs(temp-center)*volume)/den_c)
        rows[mode]["contrast_L1_to_cell_average_order3"]=float(np.sum(abs(temp-avg3)*volume)/den_a)
        rows[mode]["front_residual_to_center_cm"]=float(rows[mode]["front_cm"]-fc)
        rows[mode]["front_residual_to_order7_cell_average_front_shell_cm"]=float(rows[mode]["front_cm"]-fa7)
    initial_den=np.sum(np.maximum(ci["temperature"]-1,0)*ci["volume"])
    result={"runs":rows,
            "initial_center_to_average_contrast_L1":float(np.sum(abs(ci["temperature"]-ai["temperature"])*ci["volume"])/initial_den),
            "initial_energy_ratio_average_over_center":float(rows["average"]["initial_excess_energy_erg"]/rows["center"]["initial_excess_energy_erg"]),
            "final_profile_change_L1_to_center":float(np.sum(abs(cf["temperature"]-af["temperature"])*volume)/np.sum(np.maximum(cf["temperature"]-1,0)*volume)),
            "initialization_effect_on_front_cm":float(rows["average"]["front_cm"]-rows["center"]["front_cm"]),
            "reference_center_front_cm":float(fc),
            "reference_cell_average_order3_front_cm":float(fa3),
            "reference_cell_average_order7_front_shell_cm":float(fa7)}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"thermal256_initial_ab_results.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(8,4.6),constrained_layout=True)
    for mode,(r,s) in profiles.items():ax.plot(r,s,label=f"{mode} start")
    ax.plot(rr,sc,"k--",label="analytic center samples")
    ax.plot(rr,sa7,"k:",label="analytic cell means (order 7 on front shell)")
    ax.axhline(10,color="gray",lw=.7)
    ax.set(xlim=(47,67),ylim=(0,30),xlabel="radius (cm)",
           ylabel="shell-mean gas temperature (K)")
    ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.savefig(a.out/"thermal256_initial_ab.png",dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
