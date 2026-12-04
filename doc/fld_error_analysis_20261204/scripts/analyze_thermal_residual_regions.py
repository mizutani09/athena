#!/usr/bin/env python3
"""Locate remaining thermal-wave profile error by analytic temperature band."""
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
from fld_error_audit_20261204 import A_RAD, thermal_field  # noqa: E402
from analyze_thermal_cell_average import cell_average_reference  # noqa: E402


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",nargs=2,action="append",metavar=("LABEL","HDF"),required=True)
    p.add_argument("--stem",default="thermal_residual_regions")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    bounds=(1.,2.,5.,15.,50.,np.inf)
    labels=("1–2 K","2–5 K","5–15 K","15–50 K",">50 K")
    rows={}
    for name,pathstr in a.case:
        path=Path(pathstr)
        field=thermal_field(path)
        ref=cell_average_reference(path,3)
        num=field["temperature"]
        v=field["volume"]
        trad=np.maximum(field["radiation"]/A_RAD,0)**.25
        den=float(np.sum(np.maximum(ref-1.,0)*v))
        abs_err=abs(num-ref)*v
        total=float(np.sum(abs_err))
        bands={}
        for lo,hi,label in zip(bounds[:-1],bounds[1:],labels):
            mask=(ref>=lo)&(ref<hi) if np.isfinite(hi) else ref>=lo
            # The exactly ambient far field is included in the first band.
            bands[label]={"cells":int(np.count_nonzero(mask)),
                          "temperature_L1_fraction_of_total":float(np.sum(abs_err[mask])/total),
                          "normalized_contrast_L1_contribution":float(np.sum(abs_err[mask])/den),
                          "signed_temperature_volume_integral":float(np.sum((num[mask]-ref[mask])*v[mask])),
                          "median_abs_Tgas_minus_Trad_K":float(np.median(abs(num[mask]-trad[mask]))) if np.any(mask) else None}
        radial={}
        for lo,hi in ((0.,40.),(40.,50.),(50.,60.),(60.,float("inf"))):
            mask=(field["radius"]>=lo)&(field["radius"]<hi)
            label=f"{lo:g}–{hi:g} cm" if np.isfinite(hi) else f">{lo:g} cm"
            radial[label]={"cells":int(np.count_nonzero(mask)),
                           "temperature_L1_fraction_of_total":float(np.sum(abs_err[mask])/total),
                           "normalized_contrast_L1_contribution":float(np.sum(abs_err[mask])/den)}
        rows[name]={"file":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                    "time_s":field["time"],"reference_quadrature_order":3,
                    "contrast_L1_to_analytic_cell_means":total/den,"bands":bands,
                    "radial_bands":radial}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/f"{a.stem}_results.json").write_text(json.dumps(rows,indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    xs=np.arange(len(labels));width=.8/len(rows)
    for i,(name,d) in enumerate(rows.items()):
        yy=[d["bands"][label]["temperature_L1_fraction_of_total"] for label in labels]
        ax.bar(xs-.4+width*(i+.5),yy,width,label=name)
    ax.set(xticks=xs,xticklabels=labels,ylabel="fraction of total absolute temperature error",
           xlabel="analytic cell-mean temperature band")
    ax.grid(axis="y",alpha=.25)
    ax.legend()
    fig.savefig(a.out/f"{a.stem}.png",dpi=180)
    print(json.dumps(rows,indent=2))


if __name__=="__main__":main()
