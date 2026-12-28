#!/usr/bin/env python3
"""Analyze successful WOR-240 time developments and nested-grid comparisons."""
import csv
import json
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=Path("/home/kosuke/simulation/wor240_runs_20261229")
OUT=HERE/"results"
NAMES=("rho","vel1","vel2","vel3","vel_mag","Pgas","Prad","Ptot",
       "Tgas","Trad","Erad","lambda","sigma_P","sigma_R")

def read_profile(directory,step):
    files=sorted(directory.glob("*.uov_x_final.*.athdf"))
    if len(files)<2: raise RuntimeError(f"missing initial/final HDF: {directory}")
    with h5py.File(files[step],"r") as h:
        x=h["x1v"][:].reshape(-1)
        v=h["user_out_var"][:,:,0,0,:].reshape(len(NAMES),-1)
        order=np.argsort(x)
        return x[order],{name:v[i,order] for i,name in enumerate(NAMES)},float(h.attrs["Time"]),int(h.attrs["NumCycles"])

def energy(v):
    return v["Pgas"]/(5/3-1)+v["Erad"]+.5*v["rho"]*(v["vel1"]**2+v["vel2"]**2+v["vel3"]**2)

def metrics(directory):
    x,ini,ti,_=read_profile(directory,0)
    xf,fin,tf,cycles=read_profile(directory,-1)
    if not np.array_equal(x,xf): raise RuntimeError("grid mismatch")
    dx=x[1]-x[0]
    mass0=np.sum(ini["rho"])*dx;mass1=np.sum(fin["rho"])*dx
    energy0=np.sum(energy(ini))*dx;energy1=np.sum(energy(fin))*dx
    log=(directory/"run.log").read_text(errors="replace")
    solver_rels=[float(s) for s in re.findall(r"\[LINEAR_FGMRES\].*?relative_residual=([0-9.eE+-]+)",log)]
    solver_iters=[int(s) for s in re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+)",log)]
    nr_iter=[int(s) for s in re.findall(r"\[NR\] status=converged iterations=(\d+)",log)]
    nr_status=re.findall(r"\[NR\] status=([^ ]+)",log)
    nr_iter_all=[int(s) for s in re.findall(r"\[NR\] status=[^ ]+ iterations=(\d+)",log)]
    backward_gate=[float(s) for s in re.findall(
        r"\[NR_BACKWARD_RETRY_GATE\] accepted=1 raw_total_max=([0-9.eE+-]+)",log)]
    resources=(directory/"resources.txt").read_text(errors="replace")
    rss=re.search(r"Maximum resident set size \(kbytes\): (\d+)",resources)
    status=json.loads((directory/"status.json").read_text())
    return x,fin,dict(tag=directory.name,n=len(x),time=tf,cycles=cycles,
        mass_relative_drift=(mass1-mass0)/mass0,
        energy_relative_drift=(energy1-energy0)/energy0,
        positive=int(all(np.all(fin[k]>0) for k in ("rho","Pgas","Erad","Tgas","Trad","sigma_P","sigma_R"))),
        nr_count=len(nr_iter),nr_iter_total=sum(nr_iter),
        nr_iter_total_including_retries=sum(nr_iter_all),
        nr_primary_stagnation_count=nr_status.count("stagnation"),
        nr_all_converged=int(len(nr_iter)>0 and
          all(s in ("converged","dt_zero_initialization") for s in nr_status)),
        nr_all_accepted=int(bool(nr_status) and all(s in
          ("converged","dt_zero_initialization","stagnation","accepted_backward_retry")
          for s in nr_status) and nr_status.count("stagnation")==
          nr_status.count("accepted_backward_retry")),
        nr_backward_retry_count=nr_status.count("accepted_backward_retry"),
        nr_backward_gate_max=max(backward_gate) if backward_gate else 0.0,
        fgmres_count=len(solver_iters),fgmres_iter_total=sum(solver_iters),
        fgmres_max_true_rel=max(solver_rels) if solver_rels else float("nan"),
        exception_accept=int(bool(backward_gate) or any(t in log for t in
          ("inexact_accept=1","roundoff_accepted=1","precision_floor_accept=1"))),
        wall_s=status["elapsed_s"],
        launcher_peak_rss_kib=int(rss.group(1)) if rss else -1,
        rank_total_peak_rss_kib=status.get("peak_rank_total_rss_kib",""),
        rank_individual_peak_rss_kib=status.get("peak_rank_individual_rss_kib",""))

profiles={};rows=[]
for directory in sorted(RUNS.iterdir()):
    if directory.name.startswith("amr_"):continue  # active-leaf volumes: analyze_amr.py
    status=directory/"status.json"
    if not status.exists() or not json.loads(status.read_text())["ok"]:continue
    try:x,fin,row=metrics(directory)
    except Exception as exc:print("skip",directory,exc);continue
    profiles[directory.name]=(x,fin)
    rows.append(row)

for row in rows:
    tag=row["tag"]
    parsed=re.match(r"^(constant|variable|thick_constant|thick_variable|opaque_constant|opaque_variable|q_stress20|long_variable|high_v_variable|high_v_q_stress20)_n(\d+)_([ABC])$",tag)
    if not parsed:continue
    q,n,scheme=parsed.group(1),int(parsed.group(2)),parsed.group(3)
    x,v=profiles[tag]
    maxn=max(int(re.match(rf"^{q}_n(\d+)_[ABC]$",k).group(1))
             for k in profiles if re.match(rf"^{q}_n(\d+)_[ABC]$",k))
    for reference_name,reference_tag in ((f"same_scheme_N{maxn}",f"{q}_n{maxn}_{scheme}"),
                                          (f"A_N{maxn}",f"{q}_n{maxn}_A"),
                                          (f"C_N{maxn}",f"{q}_n{maxn}_C")):
        if reference_tag not in profiles:continue
        xr,vr=profiles[reference_tag]
        factor=len(xr)//len(x)
        if len(xr)%len(x):continue
        for field in ("Erad","Tgas","Trad","Pgas"):
            r=vr[field].reshape(len(x),factor).mean(axis=1)
            row[f"{field}_relL1_to_{reference_name}"]=float(np.sum(np.abs(v[field]-r))/np.sum(np.abs(r)))
        if reference_name==f"A_N{maxn}":
            erad_ref=vr["Erad"].reshape(len(x),factor).mean(axis=1)
            row[f"Erad_peak_relative_error_to_A_N{maxn}"]=(np.max(v["Erad"])-np.max(erad_ref))/np.max(erad_ref)

for row in rows:
    tag=row["tag"]
    if not tag.endswith(("_B","_C")):continue
    atag=tag[:-1]+"A"
    if atag not in profiles:continue
    _,v=profiles[tag];_,a=profiles[atag]
    for field in ("Erad","Tgas","Trad","Pgas"):
        row[f"{field}_relL1_to_A_sameN"]=float(np.sum(np.abs(v[field]-a[field]))/np.sum(np.abs(a[field])))
        row[f"{field}_max_pointwise_relative_to_A_sameN"]=float(
            np.max(np.abs(v[field]-a[field])/np.maximum(np.abs(a[field]),1e-300)))

if rows:
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/"evolution_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

for q in ("constant","variable","thick_constant","thick_variable",
          "opaque_constant","opaque_variable","q_stress20","long_variable",
          "high_v_variable","high_v_q_stress20"):
    if not all(f"{q}_n64_{s}" in profiles for s in "ABC"):continue
    fig,axs=plt.subplots(3,1,figsize=(8,8),sharex=True,layout="constrained")
    xa,va=profiles[f"{q}_n64_A"]
    for s in "ABC":
        x,v=profiles[f"{q}_n64_{s}"]
        axs[0].plot(x,v["Tgas"],label=s)
        axs[1].plot(x,v["Erad"],label=s)
        if s!="A":axs[2].plot(x,(v["Erad"]-va["Erad"])/va["Erad"],label=s+" − A")
    axs[0].set_ylabel("Tgas [K]");axs[1].set_ylabel("Erad [erg cm^-3]")
    axs[2].set_ylabel("(Erad − A)/A");axs[2].set_xlabel("x [cm]")
    for ax in axs:ax.grid(alpha=.2);ax.legend()
    axs[2].set_xlim(-100,100)
    fig.savefig(OUT/f"evolution_{q}_n64.pdf")
    fig.savefig(OUT/f"evolution_{q}_n64.png",dpi=170)

for q in ("variable","thick_variable","opaque_variable","q_stress20","long_variable",
          "high_v_variable","high_v_q_stress20"):
    maxn=256 if q in ("q_stress20","long_variable","high_v_q_stress20") else 512
    if not all(f"{q}_n{maxn}_{s}" in profiles for s in "ABC"):continue
    fig,axs=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,field in zip(axs,("Erad","Tgas")):
        for scheme in "ABC":
            subset=[r for r in rows if re.match(rf"^{q}_n\d+_{scheme}$",r["tag"])]
            subset.sort(key=lambda r:r["n"])
            vals=[(r["n"],r.get(f"{field}_relL1_to_C_N{maxn}")) for r in subset]
            vals=[(n,v) for n,v in vals if v is not None and v>0]
            if vals:ax.loglog([n for n,_ in vals],[v for _,v in vals],"o-",label=scheme)
        ax.set_xlabel("N")
        ax.set_ylabel(field+f" relative L1 to C N{maxn} cell average")
        ax.grid(alpha=.2,which="both");ax.legend()
    fig.savefig(OUT/f"evolution_convergence_{q}.pdf")
    fig.savefig(OUT/f"evolution_convergence_{q}.png",dpi=170)
print(f"analyzed {len(rows)} runs")
