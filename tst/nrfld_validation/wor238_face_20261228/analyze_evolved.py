#!/usr/bin/env python3
"""Read double HDF5 pulse profiles and solver logs for WOR-238."""
import argparse
import csv
import glob
import math
import re
from pathlib import Path

import h5py
import numpy as np


def read_profile(path):
    with h5py.File(path) as f:
        names=[x.decode() for x in f.attrs['VariableNames']]
        data=np.asarray(f['user_out_var'])
        x=np.asarray(f['x1v']).reshape(-1)
        dx=np.diff(np.asarray(f['x1f']),axis=1).reshape(-1)
        order=np.argsort(x)
        return float(f.attrs['Time']),x[order],dx[order],{
            name:data[n].reshape(-1)[order] for n,name in enumerate(names)}


def all_outputs(run):
    paths=sorted(glob.glob(str(run/'*.uov_x_final.*.athdf')))
    if not paths: raise RuntimeError(f'No HDF5 output: {run}')
    return [read_profile(p) for p in paths]


def solver_info(log):
    s=log.read_text()
    newton=re.findall(r'\[NR\] status=([^ ]+) iterations=(\d+).*?final_max=([0-9.eE+-]+)',s)
    linear=re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)',s)
    return dict(newton_count=len(newton),
                newton_fail=sum(x[0] not in ('converged','dt_zero_initialization')
                                for x in newton),
                newton_iter=sum(int(x[1]) for x in newton),
                newton_final_max=max((float(x[2]) for x in newton),default=float('nan')),
                linear_count=len(linear),linear_iter=sum(int(x[0]) for x in linear),
                linear_residual_max=max((float(x[1]) for x in linear),default=float('nan')))


def metrics(profile):
    time,x,dx,d=profile
    rho=d['rho']; v=np.vstack([d['vel1'],d['vel2'],d['vel3']])
    e=d['Pgas']/ (5.0/3.0-1.0) + d['Erad'] + 0.5*rho*np.sum(v*v,axis=0)
    return dict(time=time,mass=float(np.sum(rho*dx)),
                energy=float(np.sum(e*dx)),Erad_min=float(np.min(d['Erad'])),
                Erad_max=float(np.max(d['Erad'])),
                rho_min=float(np.min(rho)),
                vmax=float(np.max(np.sqrt(np.sum(v*v,axis=0)))),
                lambda_min=float(np.min(d['lambda'])),
                lambda_max=float(np.max(d['lambda'])),
                boundary_Erad=float(d['Erad'][np.argmin(abs(x-1.0))]))


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    methods=('A','B','C','D')
    layouts=('block16','block8')
    profiles={}
    rows=[]
    for layout in layouts:
        for method in methods:
            run=args.root/f'{layout}_{method}'
            pp=all_outputs(run);profiles[layout,method]=pp
            initial=metrics(pp[0]);info=solver_info(run/'run.log')
            for p in pp:
                m=metrics(p)
                m.update(layout=layout,method=method,
                         mass_rel=(m['mass']-initial['mass'])/initial['mass'],
                         energy_rel=(m['energy']-initial['energy'])/initial['energy'])
                m.update(info)
                rows.append(m)
    write_csv(args.output_dir/'evolved_metrics.csv',rows)
    comparisons=[]
    pairs=[(('block16','A'),('block16','D')),
           (('block8','A'),('block8','D'))]
    pairs += [(('block16',m),('block8',m)) for m in methods]
    for left,right in pairs:
        a,b=profiles[left],profiles[right]
        for pa,pb in ((a[0],b[0]),(a[-1],b[-1])):
            ta,xa,dxa,da=pa; tb,xb,dxb,db=pb
            if abs(ta-tb)>1e-14 or not np.array_equal(xa,xb):
                raise RuntimeError(f'nonmatching physical time or grid: {left} {right}')
            for name in ('rho','vel1','Pgas','Erad','lambda'):
                diff=np.abs(da[name]-db[name]);span=max(np.ptp(da[name]),1e-300)
                comparisons.append(dict(time=ta,left=f'{left[0]}_{left[1]}',
                                        right=f'{right[0]}_{right[1]}',quantity=name,
                                        L1=float(np.mean(diff)),Linf=float(np.max(diff)),
                                        L1_over_span=float(np.mean(diff)/span)))
    write_csv(args.output_dir/'evolved_comparison.csv',comparisons)
    for r in rows:
        if abs(r['time']-0.0004)<1e-10:
            print(r['layout'],r['method'],f"vmax={r['vmax']:.5g}",
                  f"Emin={r['Erad_min']:.5g}",f"energy_rel={r['energy_rel']:.3g}",
                  f"NR={r['newton_fail']}/{r['newton_count']}")

if __name__=='__main__':main()
