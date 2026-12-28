#!/usr/bin/env python3
"""Assemble full 3-D Athena outputs for an oblique radiation pulse."""
import argparse
import csv
import glob
import math
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_full(path):
    with h5py.File(path) as f:
        names=[n.decode() for n in f.attrs['VariableNames']]
        raw=np.asarray(f['user_out_var']); loc=np.asarray(f['LogicalLocations'])
        nx,ny,nz=(int(x) for x in f.attrs['RootGridSize'])
        bx,by,bz=(int(x) for x in f.attrs['MeshBlockSize'])
        if int(f.attrs['MaxLevel'])!=0: raise RuntimeError('AMR unsupported in this analysis')
        data={name:np.empty((nz,ny,nx),dtype=np.float64) for name in names}
        occupied=np.zeros((nz,ny,nx),dtype=bool)
        for b,(ix,iy,iz) in enumerate(loc):
            sl=(slice(iz*bz,(iz+1)*bz),slice(iy*by,(iy+1)*by),
                slice(ix*bx,(ix+1)*bx))
            occupied[sl]=True
            for n,name in enumerate(names): data[name][sl]=raw[n,b]
        if not np.all(occupied): raise RuntimeError('missing cells')
        dx=float(f.attrs['RootGridX1'][1]-f.attrs['RootGridX1'][0])/nx
        dy=float(f.attrs['RootGridX2'][1]-f.attrs['RootGridX2'][0])/ny
        dz=float(f.attrs['RootGridX3'][1]-f.attrs['RootGridX3'][0])/nz
        return float(f.attrs['Time']),dx*dy*dz,data


def outputs(run):
    files=sorted(glob.glob(str(run/'*.uov_x_final.*.athdf')))
    if not files: raise RuntimeError(f'No full 3D outputs in {run}')
    return [read_full(p) for p in files]


def measure(t,volume,d):
    rho=d['rho']; vsq=d['vel1']**2+d['vel2']**2+d['vel3']**2
    etot=d['Pgas']/(5/3-1)+d['Erad']+0.5*rho*vsq
    nx=rho.shape[2]; i=nx//2
    return dict(time=t,mass=float(np.sum(rho)*volume),
                energy=float(np.sum(etot)*volume),rho_min=float(np.min(rho)),
                Erad_min=float(np.min(d['Erad'])),Erad_max=float(np.max(d['Erad'])),
                lambda_min=float(np.min(d['lambda'])),
                lambda_max=float(np.max(d['lambda'])),
                vmax=float(np.max(np.sqrt(vsq))),
                interface_Erad=float(np.mean(0.5*(d['Erad'][:,:,i-1]+d['Erad'][:,:,i]))))


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    methods='ABCD';layouts=('block16','block8');profiles={};rows=[]
    for layout in layouts:
        for method in methods:
            pp=outputs(args.root/f'{layout}_{method}');profiles[layout,method]=pp
            first=measure(*pp[0])
            for p in pp:
                m=measure(*p)
                m.update(layout=layout,method=method,
                         mass_rel=(m['mass']-first['mass'])/first['mass'],
                         energy_rel=(m['energy']-first['energy'])/first['energy'])
                rows.append(m)
    write_csv(args.output_dir/'oblique_metrics.csv',rows)
    comparison=[]
    pairs=[(('block16',m),('block8',m)) for m in methods]
    pairs += [(('block8','A'),('block8',m)) for m in 'BCD']
    for left,right in pairs:
        aa=profiles[left];bb=profiles[right]
        for ia,ib in ((0,0),(-1,-1)):
            ta,_,a=aa[ia];tb,_,b=bb[ib]
            if abs(ta-tb)>1e-14: raise RuntimeError('unequal output times')
            for name in ('rho','vel1','Pgas','Erad','lambda'):
                delta=np.abs(a[name]-b[name]);scale=max(np.ptp(a[name]),1e-300)
                comparison.append(dict(time=ta,left='_'.join(left),right='_'.join(right),
                                       quantity=name,L1=float(np.mean(delta)),
                                       Linf=float(np.max(delta)),
                                       L1_over_span=float(np.mean(delta)/scale)))
    write_csv(args.output_dir/'oblique_comparison.csv',comparison)
    _,_,a=profiles['block8','A'][-1]
    _,_,d=profiles['block8','D'][-1]
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    for ax,title,arr in zip(axes,('A: Erad','D: Erad','D - A'),
                            (a['Erad'][0],d['Erad'][0],d['Erad'][0]-a['Erad'][0])):
        im=ax.imshow(arr,origin='lower',aspect='equal',extent=(0,2,0,1))
        ax.set(title=title,xlabel='x',ylabel='y');fig.colorbar(im,ax=ax)
    fig.savefig(args.output_dir/'oblique_final.png',dpi=160)
    plt.close(fig)
    for r in rows:
        if r['time']==rows[-1]['time']:
            print(r['layout'],r['method'],f"Ermin={r['Erad_min']:.6g}",
                  f"lam_min={r['lambda_min']:.6g}",
                  f"mass_rel={r['mass_rel']:.3g}",
                  f"energy_rel={r['energy_rel']:.3g}")

if __name__=='__main__':main()
