#!/usr/bin/env python3
"""Decompose thermal-wave excess energy into ambient floor, radiation and sampling."""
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
from scipy.integrate import quad

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import A_RAD, C_LIGHT, thermal_field  # noqa: E402


def analytic_energy(time):
    m,dim,cv,chi,energy=2.5,3.,.05,1e-3,3e7
    beta=1/(dim*m+2)
    alpha=dim*beta
    diff=4*A_RAD*C_LIGHT/(3*chi*cv)
    b=m*beta/(2*diff)
    integral=.5*math.gamma(1.5)*math.gamma(1+1/m)/math.gamma(2.5+1/m)
    a=((energy/cv)*b**1.5/(4*math.pi*integral))**(1/(1/m+1.5))
    support=math.sqrt(a/b)*time**beta
    one_kelvin=math.sqrt((a-time**(m*alpha))/b)*time**beta
    def raw(r):
        return time**(-alpha)*max(a-b*r*r*time**(-2*beta),0)**(1/m)
    pure=4*math.pi*cv*quad(lambda r:raw(r)*r*r,0,support,epsabs=1e-5,epsrel=1e-12)[0]
    excess=4*math.pi*cv*quad(lambda r:(raw(r)-1)*r*r,0,one_kelvin,epsabs=1e-5,epsrel=1e-12)[0]
    return {"time_s":time,"support_radius_cm":support,"one_kelvin_radius_cm":one_kelvin,
            "pure_zero_ambient_energy_erg":pure,"one_kelvin_floored_gas_excess_energy_erg":excess,
            "floor_subtraction_erg":pure-excess}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",nargs=2,action="append",metavar=("LABEL","HDF"),required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows={}
    for name,pathstr in a.case:
        path=Path(pathstr)
        d=thermal_field(path)
        tref=analytic_energy(1e-6+d["time"])
        gas=float(.05*np.sum((d["temperature"]-1)*d["volume"]))
        rad=float(np.sum((d["radiation"]-A_RAD)*d["volume"]))
        total=gas+rad
        floor=tref["one_kelvin_floored_gas_excess_energy_erg"]
        rows[name]={"file":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                    "saved_time_s":d["time"],"gas_excess_erg":gas,"radiation_excess_erg":rad,
                    "gas_plus_radiation_excess_erg":total,
                    "nominal_zero_ambient_similarity_energy_erg":3e7,
                    "difference_from_nominal_erg":total-3e7,
                    "decomposition_analytic_floor_term_erg":floor-3e7,
                    "decomposition_radiation_term_erg":rad,
                    "decomposition_discrete_gas_projection_term_erg":gas-floor,
                    "analytic_reference":tref}
        assert abs((floor-3e7)+rad+(gas-floor)-(total-3e7))<1e-6
    a.out.mkdir(parents=True,exist_ok=True)
    result={"cases":rows,
            "analytic_floor_initial":analytic_energy(1e-6),
            "analytic_floor_final":analytic_energy(1.1e-6)}
    result["floored_analytic_gas_energy_change_erg"]=(
        result["analytic_floor_final"]["one_kelvin_floored_gas_excess_energy_erg"]-
        result["analytic_floor_initial"]["one_kelvin_floored_gas_excess_energy_erg"])
    (a.out/"thermal_energy_reference_results.json").write_text(json.dumps(result,indent=2)+"\n")
    initial=[(k,v) for k,v in rows.items() if v["saved_time_s"]==0]
    fig,ax=plt.subplots(figsize=(11,4.5),constrained_layout=True)
    xx=np.arange(len(initial))
    for i,(key,label,color) in enumerate((("decomposition_analytic_floor_term_erg","1 K floor","C0"),
                                          ("decomposition_radiation_term_erg","radiation energy","C1"),
                                          ("decomposition_discrete_gas_projection_term_erg","gas projection","C2"))):
        ax.bar(xx+(i-1)*.24,[v[key] for _,v in initial],width=.23,label=label,color=color)
    ax.axhline(0,color="black",lw=.7)
    ax.set(xticks=xx,xticklabels=[k for k,_ in initial],ylabel="energy contribution (erg)")
    plt.setp(ax.get_xticklabels(),rotation=25,ha="right")
    ax.grid(axis="y",alpha=.25)
    ax.legend()
    fig.savefig(a.out/"thermal_energy_reference.png",dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
