#!/usr/bin/env python3
"""Compare identical N128 thermal-wave input with 16^3 and 32^3 mesh blocks."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import A_RAD, history, shell_front, similarity  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid(path):
    with h5py.File(path) as f:
        nx=np.asarray(f.attrs["RootGridSize"],dtype=int)
        block=np.asarray(f.attrs["MeshBlockSize"],dtype=int)
        assert np.all(f["Levels"][:]==0)
        data=np.empty((2,nx[2],nx[1],nx[0]),dtype=float)
        names=[v.decode() for v in f.attrs["VariableNames"]]
        q=f["user_out_var"]
        for b,loc in enumerate(f["LogicalLocations"][:]):
            k,j,i=(slice(int(loc[d]*block[d]),int((loc[d]+1)*block[d])) for d in (2,1,0))
            data[0,k,j,i]=q[names.index("Tgas"),b]
            data[1,k,j,i]=q[names.index("Erad"),b]
        dx=float((f.attrs["RootGridX1"][1]-f.attrs["RootGridX1"][0])/nx[0])
        return data,float(f.attrs["Time"]),dx,tuple(int(v) for v in block)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for mode in ("baseline","block32"):
        for kind in ("initial","final","history"):
            p.add_argument(f"--{mode}-{kind}",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    cases={};rows={};shells={}
    for mode in ("baseline","block32"):
        ip=getattr(a,f"{mode}_initial")
        fp=getattr(a,f"{mode}_final")
        hp=getattr(a,f"{mode}_history")
        ini,ti,dx,block=grid(ip)
        fin,tf,dx2,block2=grid(fp)
        assert block==block2 and dx==dx2 and ti==0
        h=history(hp)
        n=fin.shape[-1]
        xyz=-200+(np.arange(n)+.5)*dx
        r=np.sqrt(xyz[:,None,None]**2+xyz[None,:,None]**2+xyz[None,None,:]**2)
        v=np.full(r.size,dx**3)
        front,rr,tt=shell_front(r.ravel(),v,fin[0].ravel(),dx)
        ana=similarity(r.ravel(),1e-6+tf)[0]
        ref_front=shell_front(r.ravel(),v,ana,dx)[0]
        near=(fin[0]>=5)&(fin[0]<15)
        trad=np.maximum(fin[1]/A_RAD,0)**.25
        rows[mode]={"initial_HDF_sha256":digest(ip),"final_HDF_sha256":digest(fp),
                    "history_sha256":digest(hp),"block_size":block,"time_s":tf,
                    "cycles":len(h["all_E"])-1,"front_cm":front,
                    "front_residual_to_center_reference_cm":front-ref_front,
                    "contrast_L1_to_center":float(np.sum(abs(fin[0].ravel()-ana)*v)/np.sum(np.maximum(ana-1,0)*v)),
                    "near_front_abs_Tgas_minus_Trad_p95_K":float(np.quantile(abs(fin[0][near]-trad[near]),.95)),
                    "initial_excess_energy_erg":float(h["all_E"][0]),
                    "energy_relative_drift":float(h["all_E"][-1]/h["all_E"][0]-1)}
        cases[mode]=(ini,fin,dx)
        shells[mode]=(rr,tt)
    b_i,b_f,dx=cases["baseline"]
    c_i,c_f,_=cases["block32"]
    assert np.array_equal(b_i,c_i)
    assert abs(rows["baseline"]["time_s"]-rows["block32"]["time_s"])<1e-12
    den=np.sum(np.maximum(b_f[0]-1,0))
    result={"identical_initial_Tgas_and_Erad_grid_values":True,"runs":rows,
            "block32_minus_block16_front_cm":rows["block32"]["front_cm"]-rows["baseline"]["front_cm"],
            "final_Tgas_L1_between_block_layouts":float(np.sum(abs(c_f[0]-b_f[0]))/den),
            "final_Erad_L1_between_block_layouts":float(np.sum(abs(c_f[1]-b_f[1]))/np.sum(np.maximum(b_f[1],0)))}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"thermal128_block32_results.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,axes=plt.subplots(2,1,figsize=(8,6),constrained_layout=True)
    for mode,(rr,tt) in shells.items():
        for ax in axes: ax.plot(rr,tt,label=mode)
    for ax in axes:
        ax.axhline(10,color="gray",lw=.7)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set(xlim=(47,70),ylim=(0,30),ylabel="shell-mean Tgas (K)")
    axes[1].set(xlim=(56.5,59),ylim=(0,30),xlabel="radius (cm)",ylabel="shell-mean Tgas (K)")
    fig.savefig(a.out/"thermal128_block32.png",dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
