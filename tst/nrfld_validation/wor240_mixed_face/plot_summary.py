#!/usr/bin/env python3
"""Compare scheme differences with spatial discretization errors."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
rows={r["tag"]:r for r in csv.DictReader((OUT/"evolution_metrics.csv").open())}
families=(("variable",512),("thick_variable",512),
          ("opaque_variable",512),("q_stress20",256),
          ("long_variable",256),("high_v_variable",512),
          ("high_v_q_stress20",256))
fig,axs=plt.subplots(3,3,figsize=(12,10),layout="constrained")
for ax,(family,maxn) in zip(axs.flat,families):
    ns=[n for n in (64,128,256,512) if n<=maxn and
        all(f"{family}_n{n}_{s}" in rows for s in "ABC")]
    if not ns:continue
    for s,color in (("B","tab:orange"),("C","tab:green")):
        vals=[float(rows[f"{family}_n{n}_{s}"]["Erad_relL1_to_A_sameN"])
              for n in ns]
        filtered=[(n,v) for n,v in zip(ns,vals) if v>0]
        if filtered:ax.loglog([n for n,_ in filtered],[v for _,v in filtered],
                              "o-",color=color,label=f"{s} − A same N")
    coarse=[]
    for n in ns:
        if n==maxn:continue
        v=rows[f"{family}_n{n}_A"].get(f"Erad_relL1_to_C_N{maxn}")
        if v and float(v)>0:coarse.append((n,float(v)))
    if coarse:ax.loglog([n for n,_ in coarse],[v for _,v in coarse],
                        "s--",color="black",label=f"A − C N{maxn} coarse average")
    ax.set_title(family.replace("_"," "))
    ax.set_xlabel("N in x")
    ax.set_ylabel("Erad relative L1 [1]")
    ax.grid(alpha=.2,which="both")
    ax.legend(fontsize=7)
for ax in list(axs.flat)[len(families):]:ax.axis("off")
fig.savefig(OUT/"scheme_vs_discretization.pdf")
fig.savefig(OUT/"scheme_vs_discretization.png",dpi=180)
print(OUT/"scheme_vs_discretization.pdf")
