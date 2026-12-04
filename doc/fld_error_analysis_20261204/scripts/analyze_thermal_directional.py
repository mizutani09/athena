#!/usr/bin/env python3
"""Measure Cartesian-grid angular front variation against matched analytic samples."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import similarity  # noqa: E402


def front(radius_sum, count, temperature_sum, width):
    keep = count > 0
    rr = radius_sum[keep]/count[keep]
    tt = temperature_sum[keep]/count[keep]
    above = np.flatnonzero(tt > 10.)
    i = above[-1]
    return float(np.interp(10., [tt[i+1], tt[i]], [rr[i+1], rr[i]])), rr, tt


def measure(path, axis_cut, diagonal_cut):
    keys=("all", "axis", "diagonal")
    accum={k:{q:np.zeros(260, dtype=float) for q in ("count","radius","numeric","analytic")}
           for k in keys}
    with h5py.File(path) as f:
        names=[v.decode() for v in f.attrs["VariableNames"]]
        idx=names.index("Tgas")
        width=float(np.min(np.diff(f["x1f"][0])))
        time=float(f.attrs["Time"])
        for block in range(int(f.attrs["NumMeshBlocks"])):
            x=np.asarray(f["x1v"][block])[None,None,:]
            y=np.asarray(f["x2v"][block])[None,:,None]
            z=np.asarray(f["x3v"][block])[:,None,None]
            rad=np.sqrt(x*x+y*y+z*z)
            t=np.asarray(f["user_out_var"][idx,block],dtype=float)
            ana=similarity(rad,1e-6+time)[0]
            maxcos=np.maximum.reduce(np.broadcast_arrays(abs(x)/rad,abs(y)/rad,abs(z)/rad))
            mincos=np.minimum.reduce(np.broadcast_arrays(abs(x)/rad,abs(y)/rad,abs(z)/rad))
            region={"all":np.ones(t.shape,dtype=bool),"axis":maxcos>axis_cut,
                    "diagonal":mincos>diagonal_cut}
            bins=np.floor(rad/width).astype(int)
            for key,mask in region.items():
                if not np.any(mask):
                    continue
                b=bins[mask]
                d=accum[key]
                for var,val in (("count",None),("radius",rad),("numeric",t),("analytic",ana)):
                    d[var][:]+=np.bincount(b, weights=None if val is None else val[mask],minlength=260)[:260]
    rows={}; profiles={}
    for key,d in accum.items():
        nf,rr,nt=front(d["radius"],d["count"],d["numeric"],width)
        af,ar,at=front(d["radius"],d["count"],d["analytic"],width)
        assert np.array_equal(rr,ar)
        rows[key]={"numerical_front_cm":nf,"sampled_analytic_front_cm":af,
                   "matched_front_residual_cm":nf-af,
                   "front_shell_cell_count":int(d["count"][int(nf/width)])}
        profiles[key]=(rr,nt,at)
    return {"file":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "axis_max_direction_cosine_cut":axis_cut,
            "diagonal_min_direction_cosine_cut":diagonal_cut,
            "time_s":time,"dx_cm":width,"fronts":rows,
            "axis_minus_diagonal_residual_cm":rows["axis"]["matched_front_residual_cm"]-rows["diagonal"]["matched_front_residual_cm"]},profiles


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",action="append",nargs=2,metavar=("LABEL","HDF"),required=True)
    p.add_argument("--axis-cut",type=float,default=.95)
    p.add_argument("--diagonal-cut",type=float,default=.48)
    p.add_argument("--stem",default="thermal_directional")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows={}; profiles={}
    for label,path in a.case:
        rows[label],profiles[label]=measure(Path(path),a.axis_cut,a.diagonal_cut)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/f"{a.stem}_results.json").write_text(json.dumps(rows,indent=2)+"\n")
    fig,axes=plt.subplots(1,len(rows),figsize=(5*len(rows),4),sharey=True,constrained_layout=True)
    if len(rows)==1: axes=[axes]
    for ax,(label,fields) in zip(axes,profiles.items()):
        for key,(r,t,ref) in fields.items():
            ax.plot(r,t,label=key)
            ax.plot(r,ref,ls="--",lw=.8)
        ax.axhline(10.,color="black",lw=.6)
        ax.set(xlim=(53,65),ylim=(0,25),title=label,xlabel="radius (cm)")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("gas temperature (K); dashed: matched reference")
    fig.savefig(a.out/f"{a.stem}.png",dpi=180)
    print(json.dumps(rows,indent=2))


if __name__=="__main__": main()
