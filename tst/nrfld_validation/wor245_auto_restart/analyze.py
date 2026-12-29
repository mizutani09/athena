#!/usr/bin/env python3
"""Summarize matched restart experiments and draw true-residual/cost figures."""
import csv
import json
from pathlib import Path
import re
import statistics

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path("/home/kosuke/simulation/wor245_runs_20261229")
OUT=HERE/"results"
OUT.mkdir(exist_ok=True)

def latest_profile(run):
    files=sorted(run.glob("*uov_x_final.*.athdf"))
    if not files:return None
    with h5py.File(files[-1]) as f:
        names=[x.decode() for x in f.attrs["VariableNames"]]
        x=f["x1v"][:].ravel()
        values=f["user_out_var"][:,:,0,0,:].reshape(len(names),-1)
        order=np.argsort(x)
        return x[order],{name:values[i,order] for i,name in enumerate(names)}

def failure(log):
    if "Newton-Raphson solve failed" in log:return "newton_backtracking"
    if "FGMRES did not reach its requested relative residual" in log:return "linear_residual"
    return "other"

def first_history(log):
    rows=[]
    for line in log.splitlines():
        if line.startswith("[LINEAR_FGMRES] "):break
        if not line.startswith("[WOR245_TRUE_RESTART] "):continue
        d=dict(re.findall(r"([a-z_]+)=([^ ]+)",line))
        rows.append((int(d["iterations"]),float(d["true_relative_residual"])))
    return [(0,1.0)]+rows

files=sorted(ROOT.glob("*/result.json"))
records=[]
for f in files:
    d=json.loads(f.read_text())
    run=f.parent
    log=(run/"run.log").read_text(errors="replace")
    prof=latest_profile(run) if d["completed"] else None
    d["failure_kind"]="none" if d["completed"] else failure(log)
    d["positive"]=(all(np.all(v>0) for name,v in prof[1].items()
                       if name in ("rho","Pgas","Prad","Erad")) if prof else None)
    d["first_history"]=first_history(log)
    records.append(d)

by_tag={r["tag"]:r for r in records}
for d in records:
    d["Erad_relL1_to_fixed50"]=""
    if not d["completed"] or d["policy"]=="fixed50_500":continue
    base=by_tag.get(f"{d['case']}_fixed50_500_t{d['tlim']:g}_r{d['repeat']}")
    if not base or not base["completed"]:continue
    p,q=latest_profile(ROOT/d["tag"]),latest_profile(ROOT/base["tag"])
    if p is None or q is None or not np.allclose(p[0],q[0],rtol=0,atol=1e-14):continue
    d["Erad_relL1_to_fixed50"]=float(np.mean(np.abs(p[1]["Erad"]-q[1]["Erad"]))
                                     /np.mean(np.abs(q[1]["Erad"])))

cols=("tag","case","policy","tlim","repeat","ranks","trace","exit_code","completed","failure_kind",
      "solves","total_iterations","max_iterations","max_true_relative_residual",
      "total_preconditioner_calls","trigger_count","linear_wall_s","wall_s",
      "peak_rank_total_rss_kib","peak_single_rank_rss_kib","max_observed_ranks",
      "positive","inexact_accept","precision_floor_accept","roundoff_accepted",
      "Erad_relL1_to_fixed50","binary_sha256","input_sha256")
with (OUT/"run_metrics.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
    for d in records:w.writerow({c:d.get(c,"") for c in cols})
with (OUT/"first_solve_true_residual.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(("case","policy","iteration","true_relative_residual"))
    for case in ("normal","thin01","thin001"):
        for policy in ("fixed20_500","fixed50_500","auto20to50_500",
                       "sticky20to50_500"):
            d=by_tag.get(f"{case}_{policy}_t0.0001_r1")
            if d is None or d["restart_trace_count"]==0:continue
            for iteration,residual in d["first_history"]:
                w.writerow((case,policy,iteration,residual))

groups={}
for d in records:
    if d["repeat"] < 1:continue
    groups.setdefault((d["case"],d["policy"],d["tlim"],d["binary_sha256"],
                       d.get("trace",True),d.get("ranks",2)),[]).append(d)
summary=[]
for (case,policy,tlim,sha,trace,ranks),runs in groups.items():
    if len(runs)<3:continue
    def med(key):return statistics.median(r[key] for r in runs)
    summary.append(dict(case=case,policy=policy,tlim=tlim,trace=trace,ranks=ranks,
        launches=len(runs),
        completed=sum(r["completed"] for r in runs),
        median_wall_s=med("wall_s"),min_wall_s=min(r["wall_s"] for r in runs),
        max_wall_s=max(r["wall_s"] for r in runs),
        median_linear_wall_s=med("linear_wall_s"),
        median_total_iterations=med("total_iterations"),
        median_peak_rank_rss_mib=med("peak_rank_total_rss_kib")/1024,
        median_triggers=med("trigger_count"),binary_sha256=sha))
if summary:
    with (OUT/"repeat_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)

fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
colors={"fixed20_500":"#444444","fixed50_500":"#1f77b4",
        "auto20to50_500":"#d62728","sticky20to50_500":"#2ca02c"}
for policy in ("fixed20_500","fixed50_500","auto20to50_500"):
    key=f"thin01_{policy}_t0.0001_r1"
    if key not in by_tag:continue
    h=by_tag[key]["first_history"]
    label="auto 20→50 (both variants)" if policy=="auto20to50_500" else policy
    axs[0].plot([x for x,y in h],[y for x,y in h],"o-",ms=3,
                color=colors[policy],label=label)
axs[0].axhline(1e-8,color="0.5",lw=1,ls="--",label="target")
axs[0].set_yscale("log");axs[0].set_ylim(1e-10,2)
axs[0].set_xlabel("First Schur solve: FGMRES iterations")
axs[0].set_ylabel("True relative residual")
axs[0].legend(fontsize=7);axs[0].grid(alpha=.2)
short=[s for s in summary if s["case"]=="thin01" and s["tlim"]==0.0001
       and not s["trace"]
       and s["policy"] in colors and s["completed"]==s["launches"]]
short.sort(key=lambda r:list(colors).index(r["policy"]))
xs=np.arange(len(short))
axs[1].bar(xs,[r["median_wall_s"] for r in short],
           color=[colors[r["policy"]] for r in short])
axs[1].set_xticks(xs,[r["policy"].replace("_500","").replace("20to50","20→50")
                     for r in short],rotation=30,ha="right",fontsize=8)
axs[1].set_ylabel("Complete update wall time [s], median of 5")
axs[1].text(0.02,0.98,"fixed20 stopped at true residual 0.993",
            transform=axs[1].transAxes,va="top",fontsize=8)
axs[1].grid(axis="y",alpha=.2)
fig.savefig(OUT/"restart_residual_and_cost.pdf")
fig.savefig(OUT/"restart_residual_and_cost.png",dpi=170)
fig2,ax=plt.subplots(figsize=(7,3.6),layout="constrained")
for k,case in enumerate(("normal","thin01")):
    subset={s["policy"]:s for s in summary if s["case"]==case
            and s["tlim"]==0.0001 and not s["trace"]
            and s["ranks"]==2 and s["launches"]==5}
    for j,policy in enumerate(colors):
        if policy not in subset:continue
        s=subset[policy]
        ax.bar(k*5+j,s["median_peak_rank_rss_mib"],width=.85,
               color=colors[policy],alpha=1 if s["completed"]==5 else .45,
               label=policy if k==0 else None)
ax.set_xticks([1.5,6.5],["normal","thin opacity interface"])
ax.set_ylabel("Peak summed rank RSS [MiB], median of 5")
ax.legend(fontsize=7,ncol=2)
ax.grid(axis="y",alpha=.2)
fig2.savefig(OUT/"restart_memory.pdf")
fig2.savefig(OUT/"restart_memory.png",dpi=170)
print("wrote",OUT/"run_metrics.csv",len(records),"runs",len(summary),"repeat groups")
