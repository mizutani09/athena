#!/usr/bin/env python3
"""Plot the isolated interface-stencil trials, without modifying solver data."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np


def rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stencil",type=Path,required=True)
    p.add_argument("--observed",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    st=[r for r in rows(a.stencil) if r["mode"]=="volume"]
    ob=rows(a.observed)
    plt.rcParams.update({"font.family":"serif","mathtext.fontset":"stix",
                         "font.size":9,"axes.linewidth":0.8,
                         "lines.linewidth":1.3,"pdf.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(9.8,3.5))
    methods=[("current","Current face stencil","#0072B2","o"),
             ("bilinear","Bilinear tangential trial","#D55E00","s"),
             ("exact_tangential","Exact tangential (oracle)","#009E73","^"),
             ("quadratic_current","Quadratic normal + current tangent","#CC79A7","D"),
             ("quadratic_exact_tangential","Quadratic normal + exact tangent","#222222","v")]
    for method,label,color,marker in methods:
        series=sorted((r for r in st if r["method"]==method),key=lambda r:int(r["root_n"]))
        axes[0].loglog([int(r["root_n"]) for r in series],
                       [float(r["mean_absolute_flux_error"]) for r in series],
                       label=label,color=color,marker=marker,lw=1.3,ms=4)
    axes[0].set(xlabel="SMR root resolution $N$",ylabel="Analytic-stencil face-flux MAE")
    axes[0].set_xscale("log",base=2)
    axes[0].xaxis.set_major_locator(FixedLocator([32,64,128]))
    axes[0].xaxis.set_minor_locator(NullLocator())
    axes[0].set_xticklabels(["32","64","128"])
    axes[0].legend(fontsize=6.6,loc="lower left")
    by={(int(r["root_n"]),r["method"]):float(r["L1"]) for r in ob}
    ns=sorted({n for n,m in by if m=="current" and (n,"bilinear") in by})
    changes=[100*(by[n,"bilinear"]/by[n,"current"]-1) for n in ns]
    axes[1].plot(ns,changes,color="#D55E00",marker="s",ms=5)
    axes[1].axhline(0,color="0.35",ls="--",lw=.8)
    axes[1].set(xlabel="SMR root resolution $N$",
                ylabel="Measured change in global $L_1$ (%)\n(four siblings vs current)")
    axes[1].set_xticks([32,64],["32","64"])
    axes[1].set_ylim(-.02,.1)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.out)
    fig.savefig(a.out.with_suffix(".png"),dpi=200)


if __name__=="__main__": main()
