#!/usr/bin/env python3
"""Cell-average smooth-field comparison using the compiled WOR-240 face helper."""
import csv
import math
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
node, weight = np.polynomial.legendre.leggauss(32)
twopi = 2 * np.pi
phase = 0.37
velocity = 0.1
opacity_a = float(os.environ.get("WOR240_OPACITY_A", "1"))


def fields(x, sigma0, qkind):
    r = sigma0 * np.exp(opacity_a*np.sin(twopi*x))
    q = 1.0 if qkind == "one" else 2.0 if qkind == "two" else 1 + .5*np.cos(twopi*x)
    e = 1 + .2*np.sin(twopi*x+phase)
    de = .2*twopi*np.cos(twopi*x+phase)
    return q*r, r, q, e, de


def limiter(z):
    return (2+z)/(6+3*z+z*z)


def cell_averages(n, sigma0, qkind):
    centers = (np.arange(n)+.5)/n
    xs = centers[:,None]+node[None,:]/(2*n)
    p,r,_,e,_ = fields(xs,sigma0,qkind)
    return tuple(np.sum(a*weight[None,:],axis=1)/2 for a in (p,r,e))


def evaluate(exe, data):
    payload = "".join(",".join(f"{v:.17g}" for v in row[:-1])+f",{int(row[-1])}\n" for row in data)
    p = subprocess.run([str(exe)],input=payload,text=True,capture_output=True,check=True)
    return np.loadtxt(p.stdout.splitlines(),delimiter=",").reshape(-1,4)


records=[]
for sigma0 in (.1,100,1000):
    for qkind in ("one","two","variable"):
        for fixed in (True,False):
            for n in (32,64,128,256,512):
                p,r,e=cell_averages(n,sigma0,qkind)
                xf=(np.arange(n)+1)/n
                pf,rf,qf,ef,defdx=fields(xf,sigma0,qkind)
                true_lambda=np.full(n,1/3) if fixed else limiter(np.abs(defdx)/(rf*ef))
                ref_term=2*true_lambda*velocity*qf*defdx
                data=[(p[i],p[(i+1)%n],r[i],r[(i+1)%n],n,e[i],e[(i+1)%n],velocity,int(fixed)) for i in range(n)]
                h=2*r*np.roll(r,-1)/(r+np.roll(r,-1))
                ar=.5*(r+np.roll(r,-1))
                cap=4*n/3
                branch_h=int(np.count_nonzero(h>=cap))
                branch_cap=int(np.count_nonzero((h<cap)&(ar>cap)))
                branch_ar=n-branch_h-branch_cap
                for scheme in range(3):
                    result=evaluate(OUT/f"face_eval_{scheme}",data)
                    ratio,drift,term,lam=result.T
                    for metric,err,ref in (("ratio",ratio-qf,qf),("term",term-ref_term,ref_term)):
                        records.append(dict(opacity_a=opacity_a,sigma0=sigma0,q=qkind,fixed_lambda=int(fixed),n=n,scheme="ABC"[scheme],
                            metric=metric,l1=np.mean(np.abs(err)),linf=np.max(np.abs(err)),
                            relative_l1=np.sum(np.abs(err))/max(np.sum(np.abs(ref)),1e-30),
                            branch_h=branch_h,branch_cap=branch_cap,branch_ar=branch_ar))

suffix=f"a{opacity_a:g}"
path=OUT/f"smooth_metrics_{suffix}.csv"
previous={}
for record in records:
    key=(record["sigma0"],record["q"],record["fixed_lambda"],
         record["scheme"],record["metric"])
    old=previous.get(key)
    record["order_from_previous"]=(math.log(old/record["l1"],2)
        if old is not None and old>0 and record["l1"]>0 else "")
    previous[key]=record["l1"]
with path.open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)

fig,axs=plt.subplots(2,3,figsize=(12,7),sharex=True,layout="constrained")
for j,sigma0 in enumerate((.1,100,1000)):
    for i,metric in enumerate(("ratio","term")):
        ax=axs[i,j]
        for scheme in "ABC":
            rr=[x for x in records if x["sigma0"]==sigma0 and x["q"]=="variable"
                and x["fixed_lambda"]==0 and x["scheme"]==scheme and x["metric"]==metric]
            ax.loglog([x["n"] for x in rr],[x["l1"] for x in rr],"o-",label=scheme)
        ax.set_title(f"sigma0={sigma0:g}, {metric}")
        ax.grid(True,which="both",alpha=.2)
        ax.set_xlabel("N")
        ax.set_ylabel("L1 absolute error")
        ax.legend()
fig.savefig(OUT/f"smooth_convergence_{suffix}.pdf")
fig.savefig(OUT/f"smooth_convergence_{suffix}.png",dpi=180)
print(path)
