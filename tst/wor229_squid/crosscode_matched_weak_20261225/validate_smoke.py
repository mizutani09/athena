#!/usr/bin/env python3
"""Check the comparison-only 64^3 initial fields against Athena's LTE state."""

import argparse
import json
import mmap
import re
import sys
from pathlib import Path

import h5py
import numpy as np

RHO_UNIT = 1e-18
E_UNIT = 1e-9
L_UNIT = 1.495978707e13
T_UNIT = (E_UNIT / RHO_UNIT) * 2.381 / 8.3144621e7
AR = 7.5657e-15 * T_UNIT**4 / E_UNIT
FIELD_NAMES = ("rho", "egas", "erad")


def expected(x, y, z):
    shape = np.sin(2*np.pi*x)*np.sin(2*np.pi*y)*np.sin(2*np.pi*z)
    rho = 1000*(1+0.05*shape)
    pressure = 600*(1+0.02*shape)
    return np.stack((rho, 1.5*pressure, AR*(pressure/rho)**4), axis=-1)


def measure(numeric, target, sums):
    n = len(numeric)
    if n != len(target):
        raise ValueError("numeric / analytic cell mismatch")
    if not np.all(np.isfinite(numeric)) or np.min(numeric) <= 0:
        raise ValueError("nonfinite or nonpositive field")
    sums["cells"] += n
    sums["value_sum"] += np.sum(numeric, axis=0)
    sums["sqerr"] += np.sum((numeric-target)**2, axis=0)
    sums["max_abs_err"] = np.maximum(sums["max_abs_err"], np.max(abs(numeric-target),axis=0))
    sums["min"] = np.minimum(sums["min"], np.min(numeric,axis=0))
    sums["max"] = np.maximum(sums["max"], np.max(numeric,axis=0))


def athena(run, sums, final):
    path = next(run.glob("*.prim.00002.athdf" if final else "*.prim.00000.athdf"))
    with h5py.File(path) as h:
        names = [x.decode() for x in h.attrs["VariableNames"]]
        arr = h["prim"]
        for block in range(arr.shape[1]):
            x,y,z = (np.asarray(h[f"x{a}v"][block]) for a in (1,2,3))
            zz,yy,xx = np.meshgrid(z,y,x,indexing="ij")
            numeric = np.stack((arr[names.index("rho"),block],
                                1.5*arr[names.index("press"),block],
                                arr[names.index("Er"),block]),axis=-1).reshape(-1,3)
            measure(numeric, expected(xx,yy,zz).reshape(-1,3), sums)
        return float(h.attrs["Time"])


def ramses(run, sums, source, final):
    sys.path.insert(0, str(source / "tests/visu"))
    import visu_ramses
    import os
    old = Path.cwd()
    try:
        os.chdir(run)
        snap = visu_ramses.load_snapshot(2 if final else 1)["data"]
    finally:
        os.chdir(old)
    numeric = np.stack((snap["density"],snap["internal_energy"],
                        snap["radiative_energy_01"]),axis=-1)
    target = expected(snap["x"],snap["y"],snap["z"])
    measure(numeric,target,sums)
    return float(snap["time"])


def amrvac(run, sums, source, final):
    sys.path.insert(0, str(source / "tools/python/amrvac_pytools/datfiles/reading"))
    import datfile_utilities as dat
    path=next((run/"output").glob("*0001.dat" if final else "*0000.dat"))
    with path.open("rb") as f:
        h=dat.get_header(f)
        levels,indices,offsets=dat.get_tree_info(f)
        if h["ndim"]!=3 or h["levmax"]!=1 or np.any(levels!=1):
            raise ValueError("unexpected AMRVAC mesh")
        cells=np.asarray(h["domain_nx"],int)
        block=np.asarray(h["block_nx"],int)
        xmin=np.asarray(h["xmin"],float)
        dx=(np.asarray(h["xmax"],float)-xmin)/cells
        names=h["w_names"]
        cols=[names.index(k) for k in ("rho","e","r_e")]
        for leaf,offset in enumerate(offsets):
            f.seek(int(offset))
            shape=tuple(block)+(h["nw"],)
            raw=f.read(int(np.prod(shape))*8)
            if len(raw)!=int(np.prod(shape))*8:
                raise ValueError("truncated AMRVAC block")
            values=np.frombuffer(raw,dtype="<f8").reshape(shape,order="F")[...,cols]
            start=(np.asarray(indices[leaf],int)-1)*block
            x,y,z=[xmin[a]+(np.arange(start[a],start[a]+block[a])+.5)*dx[a]
                   for a in range(3)]
            xx,yy,zz=np.meshgrid(x,y,z,indexing="ij")
            measure(values.reshape(-1,3),expected(xx,yy,zz).reshape(-1,3),sums)
        return float(h["time"])


def castro(run, sums, final):
    plot=sorted(run.glob("plt_*"))[-1 if final else 0]
    lines=(plot/"Header").read_text().splitlines()
    nv=int(lines[1]); names=lines[2:2+nv]
    time=float(lines[3+nv]); lo=np.array([float(v) for v in lines[5+nv].split()])/L_UNIT
    hi=np.array([float(v) for v in lines[6+nv].split()])/L_UNIT
    cellh=(plot/"Level_0/Cell_H").read_text()
    boxes=re.findall(r"\(\((\d+),(\d+),(\d+)\) \((\d+),(\d+),(\d+)\) \(0,0,0\)\)",cellh)
    places=re.findall(r"FabOnDisk:\s+(\S+)\s+(\d+)",cellh)
    if not boxes or len(boxes)!=len(places):
        raise ValueError("CASTRO box / FAB mismatch")
    size=np.max(np.array([b[3:] for b in boxes],int),axis=0)+1
    dx=(hi-lo)/size
    idx={name:i for i,name in enumerate(names)}
    for box,(name,offset) in zip(boxes,places):
        blo=np.array(box[:3],int); bhi=np.array(box[3:],int)
        local=bhi-blo+1; ncell=int(np.prod(local))
        with (plot/"Level_0"/name).open("rb") as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
            start=mm.find(b"\n",int(offset))+1
            arr=np.frombuffer(mm,dtype="<f8",count=nv*ncell,offset=start).reshape(nv,ncell)
            numeric=np.stack((arr[idx["density"]]/RHO_UNIT,arr[idx["rho_e"]]/E_UNIT,
                              arr[idx["rad"]]/E_UNIT),axis=-1).copy()
        iz,iy,ix=np.meshgrid(np.arange(blo[2],bhi[2]+1),np.arange(blo[1],bhi[1]+1),
                            np.arange(blo[0],bhi[0]+1),indexing="ij")
        target=expected(lo[0]+(ix.ravel()+.5)*dx[0],
                        lo[1]+(iy.ravel()+.5)*dx[1],lo[2]+(iz.ravel()+.5)*dx[2])
        measure(numeric,target,sums)
    return time/(L_UNIT/np.sqrt(E_UNIT/RHO_UNIT))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("job",type=Path)
    ap.add_argument("--source-root",type=Path,required=True)
    ap.add_argument("--final",action="store_true",help="analyze the 2-step final fields")
    args=ap.parse_args()
    results={}
    for code in ("athena","ramses","amrvac","castro"):
        sums={"cells":0,"value_sum":np.zeros(3),"sqerr":np.zeros(3),
              "max_abs_err":np.zeros(3),"min":np.full(3,np.inf),"max":np.full(3,-np.inf)}
        run=args.job/code
        if code=="athena": t=athena(run,sums,args.final)
        elif code=="ramses": t=ramses(run,sums,args.source_root/"ramses-fld",args.final)
        elif code=="amrvac": t=amrvac(run,sums,args.source_root/"amrvac",args.final)
        else: t=castro(run,sums,args.final)
        results[code]={"time_code":t,"cells":sums["cells"],
                       "mean":dict(zip(FIELD_NAMES,(sums["value_sum"]/sums["cells"]).tolist())),
                       "rms_error":dict(zip(FIELD_NAMES,np.sqrt(sums["sqerr"]/sums["cells"]).tolist())),
                       "max_abs_error":dict(zip(FIELD_NAMES,sums["max_abs_err"].tolist())),
                       "min":dict(zip(FIELD_NAMES,sums["min"].tolist())),
                       "max":dict(zip(FIELD_NAMES,sums["max"].tolist()))}
    (args.job/("final_validation.json" if args.final else "initial_validation.json")).write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))


if __name__=="__main__":main()
