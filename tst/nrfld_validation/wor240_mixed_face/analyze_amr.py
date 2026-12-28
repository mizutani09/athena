#!/usr/bin/env python3
"""Compare active-leaf AMR fields to uniform finest-grid cell averages."""
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
RUNS=Path("/home/kosuke/simulation/wor240_runs_20261229")
NAMES=("rho","vel1","vel2","vel3","vel_mag","Pgas","Prad","Ptot",
       "Tgas","Trad","Erad","lambda","sigma_P","sigma_R")

def read(tag,when=-1):
    folder=RUNS/tag
    status=json.loads((folder/"status.json").read_text())
    if not status["ok"]:raise RuntimeError(tag+" did not complete")
    files=sorted(folder.glob("*.uov_x_final.*.athdf"))
    with h5py.File(files[when],"r") as h:
        x=h["x1v"][:].ravel();faces=h["x1f"][:];levels=h["Levels"][:]
        v=h["user_out_var"][:,:,0,0,:].reshape(len(NAMES),-1)
        widths=np.diff(faces,axis=1).ravel()
        cell_level=np.repeat(levels,faces.shape[1]-1)
        order=np.argsort(x)
        return (x[order],widths[order],cell_level[order],
                {name:v[i,order] for i,name in enumerate(NAMES)},float(h.attrs["Time"]))

def integral(v,w):
    e=v["Pgas"]/(5/3-1)+v["Erad"]+.5*v["rho"]*(v["vel1"]**2+v["vel2"]**2+v["vel3"]**2)
    return float(np.sum(w*v["rho"])),float(np.sum(w*e))

def coarse_average(x,w,xf,wf,vf):
    out=[]
    for xc,dx in zip(x,w):
        mask=(xf>=xc-dx/2-1e-8)&(xf<xc+dx/2-1e-8)
        if not np.any(mask) or not np.isclose(np.sum(wf[mask]),dx):
            raise RuntimeError(f"unmatched finest-grid cell: {xc} {dx}")
        out.append(np.sum(wf[mask]*vf[mask])/dx)
    return np.array(out)

rows=[];fields={}
for family,reference_family in (("amr_qvar","uniformfine_qvar"),
                                 ("amr_guard_qvar","uniformfine_qvar"),
                                 ("amr_high_v_qvar","uniformfine_high_v_qvar")):
  for s in "ABC":
    x,w,lev,v,t=read(f"{family}_{s}")
    x0,w0,lev0,v0,t0=read(f"{family}_{s}",0)
    xf,wf,_,vf,tf=read(f"{reference_family}_{s}")
    if not np.isclose(t,tf):raise RuntimeError("time mismatch")
    m0,e0=integral(v0,w0);m1,e1=integral(v,w)
    row=dict(family=family,scheme=s,time=t,leaf_cells=len(x),leaf_level0=int(np.count_nonzero(lev==0)),
        leaf_level1=int(np.count_nonzero(lev==1)),mass_rel_drift=(m1-m0)/m0,
        energy_rel_drift=(e1-e0)/e0,
        positive=int(all(np.all(v[k]>0) for k in ("rho","Pgas","Erad","sigma_P","sigma_R"))))
    for name in ("Erad","Tgas","Trad","Pgas"):
        ref=coarse_average(x,w,xf,wf,vf[name])
        row[f"{name}_relL1_to_uniformfinest"]=float(np.sum(w*np.abs(v[name]-ref))/np.sum(w*np.abs(ref)))
    rows.append(row);fields[(family,s)]=(x,w,lev,v)

for row in rows:
    family=row["family"]
    s=row["scheme"]
    x,w,lev,v=fields[(family,s)]
    xa,wa,_,va=fields[(family,"A")]
    if not (np.array_equal(x,xa) and np.array_equal(w,wa)):raise RuntimeError("AMR leaf mismatch")
    row["Erad_relL1_to_A"]=float(np.sum(w*np.abs(v["Erad"]-va["Erad"]))
                                   /np.sum(w*np.abs(va["Erad"])))
    if family=="amr_guard_qvar":
        xl,wl,_,vl=fields[("amr_qvar",s)]
        if not (np.array_equal(x,xl) and np.array_equal(w,wl)):
            raise RuntimeError("guard/legacy leaf mismatch")
        row["Erad_relL1_to_legacy_same_scheme"]=float(
            np.sum(w*np.abs(v["Erad"]-vl["Erad"]))/np.sum(w*np.abs(vl["Erad"])))

xm,wm,lm,vm,tm=read("amr_qvar_mpi2_A")
xa,wa,_,va=fields[("amr_qvar","A")]
rows.append(dict(scheme="A_MPI2",time=tm,leaf_cells=len(xm),
                 Erad_relL1_to_A=float(np.sum(wm*np.abs(vm["Erad"]-va["Erad"]))
                                      /np.sum(wm*np.abs(va["Erad"])))
                 if np.array_equal(xm,xa) else float("nan")))
if (RUNS/"amr_high_v_qvar_mpi2_A"/"status.json").exists():
    xm,wm,lm,vm,tm=read("amr_high_v_qvar_mpi2_A")
    xa,wa,_,va=fields[("amr_high_v_qvar","A")]
    rows.append(dict(family="amr_high_v_qvar",scheme="A_MPI2",time=tm,
                     leaf_cells=len(xm),
                     Erad_relL1_to_A=float(np.sum(wm*np.abs(vm["Erad"]-va["Erad"]))
                                          /np.sum(wm*np.abs(va["Erad"])))
                     if np.array_equal(xm,xa) else float("nan")))
if (RUNS/"amr_high_v_guard_qvar_A"/"status.json").exists():
    xg,wg,lg,vg,tg=read("amr_high_v_guard_qvar_A")
    xa,wa,_,va=fields[("amr_high_v_qvar","A")]
    if not (np.array_equal(xg,xa) and np.array_equal(wg,wa)):
        raise RuntimeError("high-v guard/legacy leaf mismatch")
    rows.append(dict(family="amr_high_v_guard_qvar",scheme="A",time=tg,
                     leaf_cells=len(xg),
                     Erad_relL1_to_legacy_same_scheme=float(
                         np.sum(wg*np.abs(vg["Erad"]-va["Erad"]))
                         /np.sum(wg*np.abs(va["Erad"])))))
keys=list(dict.fromkeys(k for row in rows for k in row))
with (OUT/"amr_metrics.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)

fig,axs=plt.subplots(2,1,figsize=(9,6),sharex=True,layout="constrained")
for s in "ABC":
    x,w,lev,v=fields[("amr_qvar",s)]
    axs[0].plot(x,v["Erad"],".-",label=s,markersize=2)
    xf,wf,_,vf,_=read(f"uniformfine_qvar_{s}")
    ref=coarse_average(x,w,xf,wf,vf["Erad"])
    axs[1].plot(x,(v["Erad"]-ref)/ref,".-",label=s,markersize=2)
for ax in axs:
    for boundary in (-128,128):ax.axvline(boundary,color="gray",linestyle="--",linewidth=.8)
    ax.grid(alpha=.2);ax.legend()
axs[0].set_ylabel("Erad [erg cm^-3]")
axs[1].set_ylabel("AMR − uniform fine / uniform fine")
axs[1].set_xlabel("x [cm]")
axs[1].set_xlim(-200,200)
fig.savefig(OUT/"amr_interface.pdf")
fig.savefig(OUT/"amr_interface.png",dpi=170)
if ("amr_high_v_qvar","A") in fields:
    fig,axs=plt.subplots(2,1,figsize=(9,6),sharex=True,layout="constrained")
    for s in "ABC":
        x,w,lev,v=fields[("amr_high_v_qvar",s)]
        axs[0].plot(x,v["Erad"],".-",label=s,markersize=2)
        xf,wf,_,vf,_=read(f"uniformfine_high_v_qvar_{s}")
        ref=coarse_average(x,w,xf,wf,vf["Erad"])
        axs[1].plot(x,(v["Erad"]-ref)/ref,".-",label=s,markersize=2)
    for ax in axs:
        for boundary in (-128,128):ax.axvline(boundary,color="gray",linestyle="--",linewidth=.8)
        ax.grid(alpha=.2);ax.legend()
    axs[0].set_ylabel("Erad [erg cm^-3]")
    axs[1].set_ylabel("AMR − uniform fine / uniform fine")
    axs[1].set_xlabel("x [cm]")
    axs[1].set_xlim(-200,200)
    fig.savefig(OUT/"amr_interface_high_v.pdf")
    fig.savefig(OUT/"amr_interface_high_v.png",dpi=170)
print(OUT/"amr_metrics.csv")
