#!/usr/bin/env python3
"""Median and observed range of independent two-rank launches."""
import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
rows=[]
for scenario in ("opaque","q_stress20"):
    file=OUT/f"benchmark_launches_{scenario}.csv"
    if not file.exists():continue
    launches=[r for r in csv.DictReader(file.open()) if int(r["repeat"])>=0]
    for s in "ABC":
        subset=[r for r in launches if r["scheme"]==s]
        if not subset:continue
        row=dict(scenario=scenario,scheme=s,nlaunch=len(subset))
        for field in ("wall_s","rank_total_peak_rss_kib","fgmres_iterations",
                      "newton_iterations","cycle"):
            nums=[float(r[field]) for r in subset]
            row[f"{field}_median"]=statistics.median(nums)
            row[f"{field}_min"]=min(nums)
            row[f"{field}_max"]=max(nums)
        rows.append(row)

for scenario in ("opaque","q_stress20"):
    base=next((r for r in rows if r["scenario"]==scenario and r["scheme"]=="A"),None)
    if base:
        for r in rows:
            if r["scenario"]==scenario:
                r["wall_median_ratio_to_A"]=r["wall_s_median"]/base["wall_s_median"]
                r["memory_median_ratio_to_A"]=r["rank_total_peak_rss_kib_median"]/base["rank_total_peak_rss_kib_median"]

if rows:
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/"benchmark_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

    scenarios=sorted(set(r["scenario"] for r in rows))
    fig,axs=plt.subplots(len(scenarios),3,figsize=(10,3.5*len(scenarios)),
                         squeeze=False,layout="constrained")
    for i,scenario in enumerate(scenarios):
        subset=[r for r in rows if r["scenario"]==scenario]
        for ax,field,scale,label in zip(axs[i],
          ("wall_s","rank_total_peak_rss_kib","fgmres_iterations"),
          (1,1024,1),("wall [s]","rank total peak RSS [MiB]","FGMRES iterations")):
            for j,s in enumerate("ABC"):
                r=next(x for x in subset if x["scheme"]==s)
                med=r[f"{field}_median"]/scale
                lo=r[f"{field}_min"]/scale
                hi=r[f"{field}_max"]/scale
                ax.errorbar(j,med,yerr=[[med-lo],[hi-med]],fmt="o",capsize=4)
            ax.set_xticks(range(3),list("ABC"))
            ax.set_ylabel(label)
            ax.set_title(scenario.replace("_"," "))
            ax.grid(alpha=.2)
    fig.savefig(OUT/"benchmark_comparison.pdf")
    fig.savefig(OUT/"benchmark_comparison.png",dpi=170)
    print(OUT/"benchmark_summary.csv")
