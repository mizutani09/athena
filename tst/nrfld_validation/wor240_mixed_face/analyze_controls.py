#!/usr/bin/env python3
"""Matched pair differences for boundary, null, and timestep controls."""
import csv
import json
from pathlib import Path

import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=Path("/home/kosuke/simulation/wor240_runs_20261229")
NAMES=("rho","vel1","vel2","vel3","vel_mag","Pgas","Prad","Ptot",
       "Tgas","Trad","Erad","lambda","sigma_P","sigma_R")

def read(tag):
    directory=RUNS/tag
    if not (directory/"status.json").exists():return None
    status=json.loads((directory/"status.json").read_text())
    if not status["ok"]:return None
    files=sorted(directory.glob("*.uov_x_final.*.athdf"))
    if not files:return None
    with h5py.File(files[-1],"r") as h:
        x=h["x1v"][:].ravel()
        v=h["user_out_var"][:,:,0,0,:].reshape(len(NAMES),-1)
        order=np.argsort(x)
        return x[order],{name:v[i,order] for i,name in enumerate(NAMES)},float(h.attrs["Time"])

def compare(group,test,reference):
    a,b=read(test),read(reference)
    if a is None or b is None:return None
    xa,va,ta=a;xb,vb,tb=b
    if not (np.array_equal(xa,xb) and abs(ta-tb)<1e-12):
        raise RuntimeError(f"unmatched fields: {test}, {reference}")
    row=dict(group=group,test=test,reference=reference,time=ta)
    for name in ("Erad","Tgas","Trad","Pgas"):
        d=va[name]-vb[name]
        row[f"{name}_relative_L1"]=float(np.sum(np.abs(d))/np.sum(np.abs(vb[name])))
        row[f"{name}_relative_Linf"]=float(np.max(np.abs(d))/np.max(np.abs(vb[name])))
    return row

pairs=[]
for s in "ABC":
    pairs += [("meshblock",f"mb16_center_m384_{s}",f"mb8_center_m384_{s}")]
    for rank in (2,4):
        pairs += [("mpi",f"mpi{rank}_center0_{s}",f"mpi1_center0_{s}")]
    pairs += [("disabled",f"mixed_disabled_variable_n128_{s}",
               "mixed_disabled_variable_n128_A")]
    pairs += [("zero_velocity",f"zero_velocity_variable_n128_{s}",
               "zero_velocity_variable_n128_A")]
    pairs += [("half_dt",f"half_dt_variable_n128_{s}",f"variable_n128_{s}")]
    pairs += [("limiter",f"variable_limiter_n128_{s}",f"variable_n128_{s}")]
    for cfl in ("0.005","0.0025"):
        pairs += [("opaque_dt",f"opaque_dt{cfl}_variable_n128_{s}",
                   f"opaque_variable_n128_{s}")]
        pairs += [("high_v_dt",f"high_v_dt{cfl}_variable_n128_{s}",
                   f"high_v_variable_n128_{s}")]

rows=[r for group,test,reference in pairs if (r:=compare(group,test,reference))]
if rows:
    path=HERE/"results"/"control_pair_metrics.csv"
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(path, len(rows))
