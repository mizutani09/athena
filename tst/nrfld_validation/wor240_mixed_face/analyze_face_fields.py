#!/usr/bin/env python3
"""Evaluate the three face ratios and mixed terms on the same stored field."""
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

def read(tag):
    folder=RUNS/tag
    if not (folder/"status.json").exists():return None
    if not json.loads((folder/"status.json").read_text())["ok"]:return None
    file=sorted(folder.glob("*.uov_x_final.*.athdf"))[0]
    with h5py.File(file,"r") as h:
        x=h["x1v"][:].ravel()
        v=h["user_out_var"][:,:,0,0,:].reshape(len(NAMES),-1)
        order=np.argsort(x)
        return x[order],{name:v[i,order] for i,name in enumerate(NAMES)}

def G(left,right,dx):
    a=.5*(left+right)
    h=2*left*right/(left+right)
    return np.minimum(a,np.maximum(h,4/(3*dx)))

def analyze(tag):
    data=read(tag)
    if data is None:return None
    x,v=data
    dx=x[1]-x[0]
    p,r,e,vel=(v[k] for k in ("sigma_P","sigma_R","Erad","vel1"))
    if not (np.all(p>0) and np.all(r>0)):raise RuntimeError(tag+" nonpositive")
    pr,rr=np.roll(p,-1),np.roll(r,-1)
    g_r=G(r,rr,dx)
    ratios={"A":.5*(p+pr)/g_r,
            "B":G(p,pr,dx)/g_r,
            "C":.5*(p/r+pr/rr)}
    vface=.5*(vel+np.roll(vel,-1))
    slope=(np.roll(e,-1)-e)/dx
    terms={s:2/3*vface*ratio*slope for s,ratio in ratios.items()}
    face_x=x+dx/2
    with (OUT/f"face_field_{tag}.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("x_face_cm","q_left","q_right","sigma_R_left_cm-1",
                    "sigma_R_right_cm-1","Erad_left_erg_cm-3",
                    "Erad_right_erg_cm-3","velocity_face_cm_s",
                    "ratio_A","ratio_B","ratio_C",
                    "mixed_term_A_erg_cm-3_s-1","mixed_term_B_erg_cm-3_s-1",
                    "mixed_term_C_erg_cm-3_s-1"))
        for i in range(len(x)):
            w.writerow((face_x[i],p[i]/r[i],pr[i]/rr[i],r[i],rr[i],e[i],
                        np.roll(e,-1)[i],vface[i],*(ratios[s][i] for s in "ABC"),
                        *(terms[s][i] for s in "ABC")))
    rows=[]
    for s in "ABC":
        q=ratios[s];t=terms[s]
        rows.append(dict(tag=tag,scheme=s,dx=dx,n=len(x),
            q_cell_min=float(np.min(p/r)),q_cell_max=float(np.max(p/r)),
            face_ratio_min=float(np.min(q)),face_ratio_max=float(np.max(q)),
            integrated_abs_term=float(np.sum(np.abs(t))*dx),
            integrated_signed_term=float(np.sum(t)*dx),
            max_abs_term=float(np.max(np.abs(t))),
            ratio_L1_to_C=float(np.mean(np.abs(q-ratios["C"]))),
            term_abs_L1_to_C=float(np.mean(np.abs(t-terms["C"])))))
    fig,axs=plt.subplots(3,1,figsize=(8,8),sharex=True,layout="constrained")
    axs[0].plot(x,p/r,"k-",label="cell P/R",lw=1)
    for s in "ABC":
        axs[0].plot(face_x,ratios[s],".-",label=s,ms=3)
        axs[1].plot(face_x,terms[s],".-",label=s,ms=3)
        if s!="A":axs[2].plot(face_x,terms[s]-terms["A"],".-",label=s+" − A",ms=3)
    axs[0].set_ylabel("face P/R [1]")
    axs[1].set_ylabel("mixed face term [erg cm$^{-3}$ s$^{-1}$]")
    axs[2].set_ylabel("term difference to A [erg cm$^{-3}$ s$^{-1}$]")
    axs[2].set_xlabel("x [cm]")
    axs[0].set_xlim(-100,100)
    for ax in axs:ax.grid(alpha=.2);ax.legend()
    fig.savefig(OUT/f"face_field_{tag}.pdf")
    fig.savefig(OUT/f"face_field_{tag}.png",dpi=170)
    return rows

tags=("one_step_opaque_variable_n64_A","variable_n64_A",
      "thick_variable_n64_A","opaque_variable_n64_A",
      "q_stress20_n64_A","q_stress20_n128_A","q_stress20_n256_A",
      "high_v_variable_n64_A","high_v_q_stress20_n64_A")
rows=[]
for tag in tags:
    item=analyze(tag)
    if item:rows.extend(item)
if rows:
    with (OUT/"face_field_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(OUT/"face_field_metrics.csv")
