#!/usr/bin/env python3
"""Rebuild WOR-216 oblique orientation/solution/convergence/flux figures."""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from analyze_oblique import MASK, MU_ONE_AXIS, exact_for_block


def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def setup():
    plt.rcParams.update({"font.family": "serif", "font.size": 10,
                         "axes.labelsize": 10, "axes.titlesize": 10,
                         "legend.fontsize": 8, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "lines.linewidth": 1.35,
                         "axes.linewidth": .9, "pdf.fonttype": 42,
                         "savefig.dpi": 220})


def save(fig, path):
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=230)
    plt.close(fig)


def figure_a(out):
    n = 64
    x = (np.arange(n)+.5)/n
    y = x.copy()
    xx, yy = np.meshgrid(x, y)
    modes = {"A": (xx, r"normal: $k=(2\pi,0,0)$", (1, 0)),
             "B": (yy, r"tangential: $k=(0,2\pi,0)$", (0, 1)),
             "C": (xx+yy, r"oblique: $k=(2\pi,2\pi,0)$", (1, 1))}
    fig, axs = plt.subplots(1, 3, figsize=(10.3, 3.4), constrained_layout=True)
    for ax, (case, (arg, label, vector)) in zip(axs, modes.items()):
        coarse = 1+.05*np.sinc(1/n)**MASK[case].bit_count()*np.cos(2*math.pi*arg)
        nf = 2*n
        xf = (np.arange(nf)+.5)/nf
        xxf, yyf = np.meshgrid(xf, xf)
        fine_phase = {"A": xxf, "B": yyf, "C": xxf+yyf}[case]
        fine = 1+.05*np.sinc(1/nf)**MASK[case].bit_count()*np.cos(2*math.pi*fine_phase)
        val = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)
        val[:,nf//4:3*nf//4] = fine[:,nf//4:3*nf//4]
        im = ax.imshow(val, origin="lower", extent=(0,1,0,1), cmap="viridis",
                       vmin=.95, vmax=1.05, interpolation="nearest")
        ax.axvspan(.25,.75, color="white", alpha=.11)
        for face in (.25,.75):ax.axvline(face,color="white",ls="--",lw=1.1)
        for q in np.arange(0,1+1e-12,8/n):
            ax.axvline(q,color="white",alpha=.25,lw=.5)
            ax.axhline(q,color="white",alpha=.25,lw=.5,
                       xmin=0,xmax=.25)
            ax.axhline(q,color="white",alpha=.25,lw=.5,
                       xmin=.75,xmax=1)
        # Refined 8-cell MeshBlocks have half the root-block width.
        for q in np.arange(.25,.75+1e-12,4/n):
            ax.axvline(q,color="white",alpha=.32,lw=.55)
        for q in np.arange(0,1+1e-12,4/n):
            ax.axhline(q,color="white",alpha=.32,lw=.55,xmin=.25,xmax=.75)
        dx,dy = vector
        scale = .18/math.hypot(dx,dy)
        ax.arrow(.08,.08,dx*scale,dy*scale,color="white",width=.007,
                 head_width=.036,length_includes_head=True)
        ax.set_title(f"Case {case}: {label}")
        ax.set_xlabel("$x$")
    axs[0].set_ylabel("$y$")
    fig.colorbar(im, ax=axs, label="Initial cell-averaged $E_r$", fraction=.022, pad=.02)
    fig.suptitle(r"Periodic $x,y\in[0,1]$; refined slab $0.25\leq x\leq0.75$; MeshBlocks $8^3$", y=1.03)
    save(fig,out/"figure_a_orientation")


def figure_a_d(out):
    n=64
    q=(np.arange(n)+.5)/n
    xx,tt=np.meshgrid(q,q)
    coarse_fixed=.5+1/(2*n)
    coarse=1+.05*np.sinc(1/n)**3*np.cos(2*math.pi*(xx+tt+coarse_fixed))
    nf=2*n
    qf=(np.arange(nf)+.5)/nf
    xxf,ttf=np.meshgrid(qf,qf)
    values=np.repeat(np.repeat(coarse,2,axis=0),2,axis=1)
    fine_fixed=.5+1/(2*nf)
    fine=1+.05*np.sinc(1/nf)**3*np.cos(2*math.pi*(xxf+ttf+fine_fixed))
    values[:,nf//4:3*nf//4]=fine[:,nf//4:3*nf//4]
    fig,axs=plt.subplots(1,2,figsize=(7.0,3.4),constrained_layout=True)
    for ax,axis in zip(axs,("y","z")):
        im=ax.imshow(values,origin="lower",extent=(0,1,0,1),
                     vmin=.95,vmax=1.05,cmap="viridis",interpolation="nearest")
        ax.axvspan(.25,.75,color="white",alpha=.1)
        for face in (.25,.75):ax.axvline(face,color="white",ls="--",lw=1)
        for p in np.arange(0,1+1e-12,16/n):
            ax.axvline(p,color="white",alpha=.22,lw=.5)
            ax.axhline(p,color="white",alpha=.22,lw=.5,xmin=0,xmax=.25)
            ax.axhline(p,color="white",alpha=.22,lw=.5,xmin=.75,xmax=1)
        # At root N=64 the production-sized D control uses 16^3 MeshBlocks:
        # their refined-level physical width is 8/N.
        for p in np.arange(.25,.75+1e-12,8/n):ax.axvline(p,color="white",alpha=.3,lw=.55)
        for p in np.arange(0,1+1e-12,8/n):
            ax.axhline(p,color="white",alpha=.3,lw=.55,xmin=.25,xmax=.75)
        ax.arrow(.07,.08,.13,.13,color="white",width=.006,head_width=.027,
                 length_includes_head=True)
        ax.set_xlabel("$x$")
        ax.set_ylabel(f"${axis}$")
        other = "z" if axis == "y" else "y"
        ax.set_title(f"$x$–${axis}$ slice (${other}\\simeq0.5$)")
    fig.colorbar(im,ax=axs,label="Initial cell-averaged $E_r$",fraction=.03,pad=.02)
    fig.suptitle(r"Case D: $k=(2\pi,2\pi,2\pi)$; root $N=64$, MeshBlocks $16^3$",y=1.04)
    save(fig,out/"figure_a_caseD_3d_slices")


def map_slice(directory, case, n):
    path=sorted(directory.glob("*.fields.*.athdf"))[-1]
    history=np.atleast_2d(np.loadtxt(next(directory.glob("*.hst")), comments="#"))
    decay=np.prod(1/(1+MU_ONE_AXIS*MASK[case].bit_count()*np.diff(history[:,0])))
    size=2*n
    actual=np.full((size,size),np.nan)
    error=np.full((size,size),np.nan)
    with h5py.File(path) as h:
        names=[q.decode() if isinstance(q,bytes) else q for q in h.attrs["VariableNames"]]
        idx=names.index("Er")
        ztarget=.5 if case=="D" else 4/n
        for b in range(len(h["Levels"])):
            edges=[np.asarray(h[f"x{j}f"][b]) for j in (1,2,3)]
            if not (edges[2][0]<=ztarget<edges[2][-1]):continue
            k=np.searchsorted(edges[2],ztarget,side="right")-1
            ex,_,_=exact_for_block(edges,case,decay)
            val=np.asarray(h["user_out_var"][idx,b,k])
            err=val-ex[k if ex.shape[0]>1 else 0]
            refinement=round(1/(edges[0][1]-edges[0][0]))
            scale=size//refinement
            i0=round(edges[0][0]*size);j0=round(edges[1][0]*size)
            fullv=np.repeat(np.repeat(val,scale,axis=0),scale,axis=1)
            fulle=np.repeat(np.repeat(err,scale,axis=0),scale,axis=1)
            j1=j0+fullv.shape[0];i1=i0+fullv.shape[1]
            actual[j0:j1,i0:i1]=fullv
            error[j0:j1,i0:i1]=fulle
    if np.isnan(actual).any():raise ValueError(f"incomplete map: {directory}")
    return actual,error


def figure_b(out, runs, summary):
    for case in ("B","C","D"):
        available=[q for q in summary if q["case"]==case and
                   int(q["root_nx"])==64]
        if len(available)<3:continue
        maps=[]
        for kind in ("uniform","smr_on","smr_off"):
            candidates=[q for q in available if q["kind"]==kind]
            record=next((q for q in candidates if q.get("meshblock_size")=="16"),
                        candidates[0])
            maps.append(map_slice(runs/Path(record["run_path"]).name,case,64))
        lim=max(np.nanmax(abs(e)) for _,e in maps)
        fig,axs=plt.subplots(3,2,figsize=(7.4,9),constrained_layout=True)
        for axpair,kind,(value,error) in zip(axs,("Uniform","SMR, tangential on","SMR, tangential off"),maps):
            im0=axpair[0].imshow(value,origin="lower",extent=(0,1,0,1),
                                 vmin=.95,vmax=1.05,cmap="viridis",interpolation="nearest")
            im1=axpair[1].imshow(error,origin="lower",extent=(0,1,0,1),
                                 vmin=-lim,vmax=lim,cmap="RdBu_r",interpolation="nearest")
            for ax in axpair:
                for face in (.25,.75):ax.axvline(face,color="black",ls="--",lw=.75)
                ax.set_ylabel("$y$")
                ax.set_xlabel("$x$")
            axpair[0].set_title(f"{kind}: $E_r$")
            axpair[1].set_title(f"{kind}: signed error")
        fig.colorbar(im0,ax=axs[:,0],label="$E_r$",fraction=.025,pad=.02)
        fig.colorbar(im1,ax=axs[:,1],label="Numerical minus analytic BE cell average",fraction=.025,pad=.02)
        fig.suptitle(f"Case {case}, root $N_x=64$, finest $N_x=128$, $t=0.003$",y=1.01)
        save(fig,out/f"figure_b_case{case}_final_error")
        # A second view resolves the small errors hidden by the common scale
        # when the without-reconstruction panel has a much larger excursion.
        small=max(np.nanmax(abs(maps[0][1])),np.nanmax(abs(maps[1][1])))
        fig,axes=plt.subplots(1,3,figsize=(9.0,3.2),constrained_layout=True)
        for ax,kind,(_,error) in zip(axes,("Uniform","SMR on","SMR off (clipped)"),maps):
            image=ax.imshow(error,origin="lower",extent=(0,1,0,1),
                            vmin=-small,vmax=small,cmap="RdBu_r",interpolation="nearest",
                            aspect="auto")
            ax.axvline(.25,color="black",ls="--",lw=.75)
            ax.set_xlim(.18,.32)
            ax.set_xlabel("$x$")
            ax.set_title(kind)
        axes[0].set_ylabel("$y$")
        fig.colorbar(image,ax=axes,label="Signed error (common zoom scale)",fraction=.025,pad=.02)
        fig.suptitle(f"Case {case}: left coarse–fine interface detail; root $N_x=64$",y=1.04)
        save(fig,out/f"figure_b_case{case}_interface_zoom")


def figure_c(out, summary):
    cases=[c for c in "ABCD" if any(q["case"]==c for q in summary)]
    fig,axs=plt.subplots(1,len(cases),figsize=(3.5*len(cases),3.5),
                         squeeze=False,constrained_layout=True)
    colors={"uniform":"#285A8E","smr_on":"#C64632","smr_off":"#6C5AA4"}
    labels={"uniform":"Uniform","smr_on":"SMR, tangential on","smr_off":"SMR, tangential off"}
    for ax,c in zip(axs[0],cases):
        for kind,marker in (("uniform","s"),("smr_on","o"),("smr_off","^")):
            q=sorted((x for x in summary if x["case"]==c and x["kind"]==kind
                      and (c!="D" or int(x["root_nx"])!=64
                           or x.get("meshblock_size")=="16"
                           or not any(y["case"]=="D" and y["kind"]==kind
                                      and y["root_nx"]=="64" and y.get("meshblock_size")=="16"
                                      for y in summary))),
                     key=lambda x:int(x["finest_nx"]))
            if not q:continue
            xx=np.array([int(x["finest_nx"]) for x in q])
            yy=np.array([float(x["L1"]) for x in q])
            ax.loglog(xx,yy,marker=marker,color=colors[kind],label=labels[kind])
        xguide=np.array([64,128,256]);ybase=max(float(x["L1"]) for x in summary if x["case"]==c and int(x["finest_nx"])==64)
        ax.loglog(xguide,ybase*(xguide/64.)**-2,ls="--",lw=1,color="gray",label="$N^{-2}$ guide")
        ax.set_xticks([64,128,256],labels=["64","128","256"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(f"Case {c}")
        ax.set_xlabel("Finest $N_x$")
        ax.grid(alpha=.23,which="both")
        if ax==axs[0,0]:ax.set_ylabel("Volume-weighted absolute $L_1(E_r)$")
    axs[0,-1].legend(frameon=False,fontsize=7)
    fig.suptitle("Spatial error against analytic backward-Euler cell averages",y=1.05)
    save(fig,out/"figure_c_spatial_convergence")


def figure_d(out, summary, flux):
    b=[r for r in flux if r["case"]=="B"]
    if not b:return
    ns=sorted(set(int(r["root_nx"]) for r in b))
    selected=64 if 64 in ns else ns[0]
    fig,axs=plt.subplots(1,3,figsize=(10,3.2),constrained_layout=True)
    for ax,kind,color in ((axs[0],"smr_on","#C64632"),(axs[1],"smr_off","#6C5AA4")):
        q=[r for r in b if int(r["root_nx"])==selected and r["kind"]==kind
           and float(r["x"])==.25]
        z0=min(float(r["z"]) for r in q)
        q=sorted((r for r in q if abs(float(r["z"])-z0)<1e-12),key=lambda r:float(r["y"]))
        ax.plot([float(r["y"]) for r in q],[float(r["flux_over_DAk"]) for r in q],
                color=color,lw=1.2)
        ax.axhline(0,color="black",lw=.7)
        ax.set_xlabel("$y$ at interface $x=0.25$")
        ax.set_ylabel(r"Inward $F_x/(D A |k|)$")
        ax.set_title(f"Case B: {kind.replace('_',' ')}; finest $N_x={2*selected}$")
    for kind,color,marker in (("smr_on","#C64632","o"),("smr_off","#6C5AA4","^")):
        q=sorted((r for r in summary if r["case"]=="B" and r["kind"]==kind),
                 key=lambda r:int(r["finest_nx"]))
        axs[2].loglog([int(r["finest_nx"]) for r in q],
                      [float(r["subface_abs_mean_over_DAk"]) for r in q],
                      marker=marker,color=color,label=kind.replace('_',' '))
    axs[2].set_xticks([64,128,256],labels=["64","128","256"])
    axs[2].xaxis.set_minor_locator(NullLocator())
    axs[2].set_xlabel("Finest $N_x$")
    axs[2].set_ylabel(r"Area-mean $|F_x|/(D A |k|)$")
    axs[2].legend(frameon=False)
    axs[2].grid(alpha=.23,which="both")
    fig.suptitle("Case B: committed fine-subface flux (analytic $F_x=0$)",y=1.05)
    save(fig,out/"figure_d_tangential_spurious_flux")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    setup()
    summary=rows(a.analysis/"summary.csv")
    flux=rows(a.analysis/"caseB_subface_flux.csv")
    figure_a(a.out)
    if any(q["case"]=="D" for q in summary):figure_a_d(a.out)
    figure_b(a.out,a.runs,summary)
    figure_c(a.out,summary)
    figure_d(a.out,summary,flux)


if __name__=="__main__":main()
