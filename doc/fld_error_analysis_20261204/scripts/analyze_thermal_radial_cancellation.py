#!/usr/bin/env python3
"""Separate radial-mean thermal-wave residual from angular cancellation within shells."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import h5py

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import thermal_field  # noqa: E402
from analyze_thermal_cell_average import cell_average_reference  # noqa: E402


def exact_radius_index(path, width):
    """Integer squared center radius in half-cell units, in HDF block order."""
    parts=[]
    with h5py.File(path) as h:
        for block in range(len(h["x1v"])):
            x=np.rint(2*np.asarray(h["x1v"][block])/width).astype(np.int32)[None,None,:]
            y=np.rint(2*np.asarray(h["x2v"][block])/width).astype(np.int32)[None,:,None]
            z=np.rint(2*np.asarray(h["x3v"][block])/width).astype(np.int32)[:,None,None]
            parts.append(np.broadcast_to(x*x+y*y+z*z,np.broadcast_shapes(x.shape,y.shape,z.shape)).ravel())
    return np.concatenate(parts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",nargs=2,action="append",metavar=("LABEL","HDF"),required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows={}
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    for name,pathstr in a.case:
        path=Path(pathstr)
        d=thermal_field(path)
        ref=cell_average_reference(path,5)
        delta=d["temperature"]-ref
        v=d["volume"]
        den=float(np.sum(np.maximum(ref-1,0)*v))
        b=np.floor(d["radius"]/d["dx"]).astype(int)
        vol=np.bincount(b,weights=v)
        center=np.bincount(b,weights=d["radius"]*v)/np.maximum(vol,1e-300)
        signed=np.bincount(b,weights=delta*v)
        absolute=np.bincount(b,weights=abs(delta)*v)
        kept=vol>0
        rad=center[kept]
        mean=signed[kept]/vol[kept]
        mean_abs=absolute[kept]/vol[kept]
        point_L1=float(np.sum(absolute)/den)
        radial_L1=float(np.sum(abs(signed))/den)
        q=exact_radius_index(path,d["dx"])
        assert len(q)==len(delta)
        assert np.max(abs(np.sqrt(q)*d["dx"]/2-d["radius"]))<1e-4
        exact_signed=np.bincount(q,weights=delta*v)
        exact_L1=float(np.sum(abs(exact_signed))/den)
        hot=ref>50
        hot_point=float(np.sum(abs(delta[hot])*v[hot])/den)
        # Compute the cancellation only inside the hot-cell subset of each shell.
        hot_signed=np.bincount(b[hot],weights=delta[hot]*v[hot],minlength=len(vol))
        hot_radial=float(np.sum(abs(hot_signed))/den)
        hot_exact_signed=np.bincount(q[hot],weights=delta[hot]*v[hot],minlength=len(exact_signed))
        hot_exact=float(np.sum(abs(hot_exact_signed))/den)
        rows[name]={"file":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                    "time_s":d["time"],"reference_quadrature_order":5,
                    "pointwise_contrast_L1":point_L1,
                    "radial_shell_mean_contrast_L1":radial_L1,
                    "fraction_of_pointwise_L1_canceled_within_shells":1-radial_L1/point_L1,
                    "exact_radius_grouped_contrast_L1":exact_L1,
                    "fraction_of_pointwise_L1_canceled_at_exact_radius":1-exact_L1/point_L1,
                    "hot_above50K_pointwise_contrast_L1":hot_point,
                    "hot_above50K_shell_mean_contrast_L1":hot_radial,
                    "hot_fraction_canceled_within_shells":1-hot_radial/hot_point,
                    "hot_above50K_exact_radius_grouped_contrast_L1":hot_exact,
                    "hot_fraction_canceled_at_exact_radius":1-hot_exact/hot_point,
                    "shell_profile":{"radius_cm":rad.tolist(),"mean_delta_T_K":mean.tolist(),
                                     "mean_abs_delta_T_K":mean_abs.tolist()}}
        axes[0].plot(rad,mean,label=name)
        axes[1].plot(rad,mean_abs,label=name)
    axes[0].axhline(0,color="black",lw=.7)
    axes[0].set(ylabel="radial shell mean ΔTgas (K)")
    axes[1].set(xlabel="radius (cm)",ylabel="shell mean |ΔTgas| (K)")
    for ax in axes:
        ax.set_xlim(0,85)
        ax.grid(alpha=.25)
        ax.legend()
    a.out.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.out/"thermal_radial_cancellation.png",dpi=180)
    (a.out/"thermal_radial_cancellation_results.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps({k:{kk:vv for kk,vv in d.items() if kk!='shell_profile'} for k,d in rows.items()},indent=2))


if __name__=="__main__":main()
