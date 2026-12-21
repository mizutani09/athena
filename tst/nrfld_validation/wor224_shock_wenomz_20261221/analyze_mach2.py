#!/usr/bin/env python3
"""Audit and compare four source-matched N256 Mach-2 radiative shocks."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"wor221_226_20261209"))
from wor224_analyze_mach2 import RGAS, average, point, profile, records, reference, rel_l1, history_stationarity

METHODS=("plm","ppm3f","wenoz","wenomz")
LABELS={"plm":"PLM","ppm3f":"PPM (3f)","wenoz":"WENO-Z","wenomz":"WENO-MZ"}
COLORS={"plm":"#333333","ppm3f":"#d95f02","wenoz":"#1b9e77","wenomz":"#7570b3"}
ARAD=7.5657e-15
REFSHA="ae0b0ae9aeb47beeb986739e00235e9a519c791be7c2678aeb5d49f0eaa2b835"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def shock_shift(x,rho):
    i=int(np.argmax(np.abs(np.diff(rho))))
    return -float((x[i]+x[i+1])/2)

def half_max_width(x,y,base,region=(-30,80)):
    m=(x>=region[0])&(x<=region[1]);xx=x[m];yy=y[m]
    k=int(np.argmax(yy));height=float(yy[k]-base)
    if height<=0:return float("nan")
    threshold=base+height/2
    def crossing(a,b):
        return float(xx[a]+(threshold-yy[a])*(xx[b]-xx[a])/(yy[b]-yy[a]))
    left=next((crossing(i,i+1) for i in range(k-1,-1,-1) if yy[i]<threshold<=yy[i+1]),float("nan"))
    right=next((crossing(i,i+1) for i in range(k,len(xx)-1) if yy[i]>=threshold>yy[i+1]),float("nan"))
    return right-left

def load_snapshots(run):
    snaps=[]
    for p in (run/"output").glob("*.uov_x.*.athdf"):
        x,l,r,d,t=profile(p)
        with h5py.File(p) as f: cycles=int(f.attrs["NumCycles"])
        snaps.append((t,cycles,p,x,l,r,d))
    return sorted(snaps,key=lambda v:v[0])

def evaluate(method,root,ref):
    run=root/f"n256_{method}_full"
    if not (run/"complete.txt").exists():raise RuntimeError(f"incomplete {run}")
    manifest=json.loads((run/"manifest.json").read_text())
    if manifest["exit_code"]!=0:raise RuntimeError(f"bad exit {run}")
    snaps=load_snapshots(run)
    if len(snaps)<11 or abs(snaps[-1][0]-.05)>1e-12:raise RuntimeError(f"bad output time {run}")
    t,cycles,hdf,x,left,right,d=snaps[-1]
    if len(x)!=256:raise RuntimeError(f"wrong grid {run}")
    for k,v in d.items():
        if not np.all(np.isfinite(v)) or (k in ("rho","P_gas","T_gas","E_rad","T_rad") and np.min(v)<=0):
            raise RuntimeError(f"bad field {method}:{k}")
    shift=shock_shift(x,d["rho"])
    x=x+shift;left=left+shift;right=right+shift;dx=right-left
    local=(left>=-30)&(right<=80)
    wide=(left>=-800)&(right<=400)
    precursor=(left>=-300)&(right<=-30)
    if not (local.any() and precursor.any()):raise RuntimeError("empty comparison region")
    def refs(mask):
        rr=average(ref,"rho_g_cm3",left[mask],right[mask]);pp=average(ref,"p_dyn_cm2",left[mask],right[mask]);ee=average(ref,"Er_erg_cm3",left[mask],right[mask])
        return rr,pp/(rr*RGAS),ee,(ee/ARAD)**.25
    rr,tt,ee,tr=refs(wide)
    _,tlocal,_,trlocal=refs(local)
    _,tpre,_,trpre=refs(precursor)
    log=(run/"stdout.log").read_text(errors="replace")
    nr=[r for r in records(log,"[NR] status=") if r.get("stage")=="0"]
    linear=records(log,"[LINEAR_FGMRES]")
    if len(nr)!=cycles or any(r.get("status")!="converged" or float(r["final_max"])>1e-12 for r in nr):
        raise RuntimeError(f"Newton issue {method}")
    if not linear or any(float(r["relative_residual"])>float(r["target"])*(1+1e-12) or r.get("inexact_accept")=="1" for r in linear):
        raise RuntimeError(f"linear issue {method}")
    if any(s in log for s in ("FATAL ERROR","accepted_relaxed","accepted_backward_retry","backtracking_exhausted")):
        raise RuntimeError(f"exceptional acceptance {method}")
    hist=next((run/"output").glob("*.hst"))
    stationarity=history_stationarity(hist)
    history_array=np.loadtxt(hist)
    history_late=history_array[(history_array[:,0]>=.04)&(history_array[:,0]<=.05)]
    loc_peak=int(np.argmax(d["T_gas"][local]));peak=float(d["T_gas"][local][loc_peak]);peak_x=float(x[local][loc_peak])
    peak_ref=float(np.max(tlocal))
    point_x=np.linspace(-30,80,20000);pr=point(ref,"rho_g_cm3",point_x);pp=point(ref,"p_dyn_cm2",point_x);point_t=pp/(pr*RGAS)
    point_tr=(point(ref,"Er_erg_cm3",point_x)/ARAD)**.25
    row=dict(method=method,time_s=t,cycles=cycles,shock_shift_cm=shift,
             Tgas_peak_K=peak,Tgas_peak_x_cm=peak_x,Tgas_peak_reference_cell_K=peak_ref,Tgas_peak_reference_point_K=float(np.max(point_t)),
             spike_nonneq_halfmax_width_cm=half_max_width(x,d["T_gas"]-d["T_rad"],0),
             reference_cell_nonneq_halfmax_width_cm=half_max_width(x[local],tlocal-trlocal,0),
             reference_point_nonneq_halfmax_width_cm=half_max_width(point_x,point_t-point_tr,0),
             positive_local_Tgas_excess_K_cm=float(np.sum(np.maximum(d["T_gas"][local]-tlocal,0)*dx[local])),
             negative_local_Tgas_excess_K_cm=float(np.sum(np.maximum(tlocal-d["T_gas"][local],0)*dx[local])),
             local_Tgas_cell_average_l1=rel_l1(d["T_gas"][local],tlocal,dx[local]),
             wide_rho_cell_average_l1=rel_l1(d["rho"][wide],rr,dx[wide]),
             wide_Erad_cell_average_l1=rel_l1(d["E_rad"][wide],ee,dx[wide]),
             wide_Trad_cell_average_l1=rel_l1(d["T_rad"][wide],tr,dx[wide]),
             precursor_Tgas_cell_average_l1=rel_l1(d["T_gas"][precursor],tpre,dx[precursor]),
             precursor_Trad_cell_average_l1=rel_l1(d["T_rad"][precursor],trpre,dx[precursor]),
             max_local_Tgas_overshoot_K=float(np.max(d["T_gas"][local]-tlocal)),
             max_local_Tgas_undershoot_K=float(np.min(d["T_gas"][local]-tlocal)),
             min_rho=float(np.min(d["rho"])),min_Tgas=float(np.min(d["T_gas"])),min_Erad=float(np.min(d["E_rad"])),
             max_newton_final_max=max(float(r["final_max"]) for r in nr),max_true_linear_residual=max(float(r["relative_residual"]) for r in linear),
             max_newton_iterations=max(int(r["iterations"]) for r in nr),total_fgmres_iterations=sum(int(r["iterations"]) for r in linear),
             wall_time_s=manifest["wall_time_s"],binary_sha256=manifest["binary_sha256"],src_tree=manifest["src_tree"],input_sha256=manifest["input_sha256"],hdf_sha256=sha(hdf))
    row.update(stationarity)
    row["Tgas_max_range_0p04_0p05_K"]=float(np.ptp(history_late[:,10]))
    # Compare two late profiles after registering each density jump separately.
    late={}
    for target in (.04,.045,.05):
        pick=min(snaps,key=lambda s:abs(s[0]-target))
        if abs(pick[0]-target)>1e-5:raise RuntimeError(f"missing t={target} snapshot {method}")
        late[target]=(pick[3]+shock_shift(pick[3],pick[6]["rho"]),pick[6])
    for target in (.04,.045):
        xp,dd=late[target]
        mask=(x>=-800)&(x<=400)
        row[f"late_Tgas_l1_{target:.3f}_to_0.050"]=rel_l1(d["T_gas"][mask],np.interp(x[mask],xp,dd["T_gas"]),dx[mask])
        near=(x>=-30)&(x<=80)
        row[f"late_local_Tgas_l1_{target:.3f}_to_0.050"]=rel_l1(d["T_gas"][near],np.interp(x[near],xp,dd["T_gas"]),dx[near])
    return row,(x,d),snaps

def main():
    p=argparse.ArgumentParser();p.add_argument("run_root",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    refpath=HERE.parent/"reference/radiative_shock/mach2_semianalytic_bvp.csv"
    if sha(refpath)!=REFSHA:raise RuntimeError("reference SHA mismatch")
    ref=reference(refpath)
    rows=[];profiles={};snaps={}
    for method in METHODS:
        row,profiles[method],snaps[method]=evaluate(method,a.run_root,ref);rows.append(row)
        print(method,"peak",row["Tgas_peak_K"],"local L1",row["local_Tgas_cell_average_l1"],"wall",row["wall_time_s"],flush=True)
    if len({r["binary_sha256"] for r in rows})!=1 or len({r["src_tree"] for r in rows})!=1:raise RuntimeError("source/binary mismatch")
    def physics(path):
        return [s.strip() for s in path.read_text().splitlines() if s.strip() and not s.strip().startswith(("problem_id","xorder"))]
    if len({tuple(physics(a.run_root/f"n256_{m}_full"/"input.used")) for m in METHODS})!=1:raise RuntimeError("physical input mismatch")
    with (a.out/"mach2_n256_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    with (a.out/"mach2_n256_profiles.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(("method","x_aligned_cm","rho_g_cm3","Tgas_K","Trad_K","Erad_erg_cm3"))
        for m in METHODS:
            x,d=profiles[m]
            w.writerows(zip([m]*len(x),x,d["rho"],d["T_gas"],d["T_rad"],d["E_rad"]))
    cell_errors={}
    with (a.out/"mach2_n256_cell_average_error.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(("method","x_aligned_cm","Tgas_error_K","Trad_error_K","rho_error_g_cm3"))
        for m in METHODS:
            x,d=profiles[m];mask=(x>=-400)&(x<=200);xx=x[mask]
            dx=1500/256;left=xx-dx/2;right=xx+dx/2
            rr=average(ref,"rho_g_cm3",left,right);pp=average(ref,"p_dyn_cm2",left,right)
            ee=average(ref,"Er_erg_cm3",left,right)
            errors=(d["T_gas"][mask]-pp/(rr*RGAS),
                    d["T_rad"][mask]-(ee/ARAD)**.25,d["rho"][mask]-rr)
            cell_errors[m]=(xx,errors)
            w.writerows(zip([m]*len(xx),xx,*errors))
    xx=np.linspace(-400,200,5000);rref=point(ref,"rho_g_cm3",xx);pref=point(ref,"p_dyn_cm2",xx);eref=point(ref,"Er_erg_cm3",xx)
    tref=pref/(rref*RGAS);tradref=(eref/ARAD)**.25
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13,"pdf.fonttype":42})
    fig,ax=plt.subplots(2,2,figsize=(13,8.8),layout="constrained")
    ax[0,0].plot(xx,tref,color="0.5",lw=2,label="BVP point reference")
    ax[0,1].plot(xx,tradref,color="0.5",lw=2,label="BVP point reference")
    ax[1,0].plot(xx,tref,color="0.5",lw=2,label="BVP point reference")
    ax[1,1].plot(xx,rref,color="0.5",lw=2,label="BVP point reference")
    for m in METHODS:
        x,d=profiles[m];label=LABELS[m];color=COLORS[m]
        for axis,key in ((ax[0,0],"T_gas"),(ax[0,1],"T_rad"),(ax[1,0],"T_gas"),(ax[1,1],"rho")):
            axis.plot(x,d[key],"-o",color=color,lw=1.35,ms=2.2,label=label)
    for axis in (ax[0,0],ax[0,1]):axis.set_xlim(-400,200)
    for axis in (ax[1,0],ax[1,1]):axis.set_xlim(-35,85)
    for axis in ax.flat:axis.set_xlabel("Shock-aligned x [cm]");axis.grid(alpha=.18)
    ax[0,0].set_ylabel("Gas temperature [K]");ax[0,1].set_ylabel("Radiation temperature [K]")
    ax[1,0].set_ylabel("Gas temperature [K]");ax[1,1].set_ylabel("Density [g cm$^{-3}$]")
    ax[1,0].legend(fontsize=9,frameon=False)
    fig.savefig(a.out/"mach2_n256_four_methods.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(a.out/"mach2_n256_four_methods.png",dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    for m in METHODS:
        xx,errors=cell_errors[m];color=COLORS[m]
        ax[0].plot(xx,errors[0],"-o",color=color,lw=1.4,ms=2.5,label=LABELS[m])
        ax[1].plot(xx,errors[1],"-o",color=color,lw=1.4,ms=2.5,label=LABELS[m])
        hist=next((a.run_root/f"n256_{m}_full"/"output").glob("*.hst"))
        h=np.loadtxt(hist);sel=(h[:,0]>=.04)&(h[:,0]<=.05)
        ax[2].plot(h[sel,0],h[sel,10]-h[sel,10][0],color=color,lw=1.4,label=LABELS[m])
    ax[0].set(xlim=(-35,85),xlabel="Shock-aligned x [cm]",ylabel="Gas T − BVP cell average [K]")
    ax[1].set(xlim=(-300,80),xlabel="Shock-aligned x [cm]",ylabel="Radiation T − BVP cell average [K]")
    ax[2].set(xlabel="Time [s]",ylabel="Change in maximum gas T [K]")
    for axis in ax:axis.axhline(0,color=".6",lw=.8);axis.grid(alpha=.18)
    ax[0].legend(fontsize=9,frameon=False)
    fig.savefig(a.out/"mach2_n256_errors_and_time.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(a.out/"mach2_n256_errors_and_time.png",dpi=180)
    plt.close(fig)
    if (a.run_root/"n256_ppm3_full"/"complete.txt").exists():
        control,(xc,field),_=evaluate("ppm3",a.run_root,ref)
        if control["binary_sha256"]!=rows[0]["binary_sha256"] or control["src_tree"]!=rows[0]["src_tree"]:
            raise RuntimeError("classical PPM control source/binary mismatch")
        if physics(a.run_root/"n256_ppm3_full"/"input.used")!=physics(a.run_root/"n256_plm_full"/"input.used"):
            raise RuntimeError("classical PPM control physical input mismatch")
        with (a.out/"mach2_n256_classical_ppm_control.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(control),lineterminator="\n");w.writeheader();w.writerow(control)
        with (a.out/"mach2_n256_classical_ppm_profile.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n");w.writerow(("x_aligned_cm","rho_g_cm3","Tgas_K","Trad_K","Erad_erg_cm3"))
            w.writerows(zip(xc,field["rho"],field["T_gas"],field["T_rad"],field["E_rad"]))
    provenance={"reference_sha256":REFSHA,"raw_run_root":str(a.run_root.resolve()),
                "source_commit":json.loads((a.run_root/"n256_plm_full"/"manifest.json").read_text())["source_commit"],
                "src_tree":rows[0]["src_tree"],"binary_sha256":rows[0]["binary_sha256"],"cases":{}}
    for m in METHODS+("ppm3",):
        provenance["cases"][m]={}
        for mode in ("pilot100","full"):
            run=a.run_root/f"n256_{m}_{mode}"
            provenance["cases"][m][mode]={"path":str(run),"complete":(run/"complete.txt").exists(),
                                            **json.loads((run/"manifest.json").read_text())}
    provenance["excluded_partial_run"]=str(a.run_root/"n256_wenoz_full_interrupted_session")
    (a.out/"run_manifest.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print("wrote",a.out)

if __name__=="__main__":main()
