#!/usr/bin/env python3
"""Upper-bound local diffusion number in a saved collapse AMR snapshot.

Uses D0=c/(3 rho kappa_R), so q0>=q for a flux limiter with lambda<=1/3.
The snapshot has no lagged face coefficients; q0 is a cell-centered proxy.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np

C=2.99792458e10
LENG_UNIT=1.495978707e13
RHO_UNIT=1e-18
EGAS_UNIT=1e-9
TIME_UNIT=LENG_UNIT/math.sqrt(EGAS_UNIT/RHO_UNIT)
EXPECTED_TABLE_SHA='d92fc783ad12b89fa602fbbcb1e86243e63a2a728f661e39535fa633705da377'


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def log_bilinear(x,y,xa,ya,z):
    i=np.clip(np.searchsorted(xa,x)-1,0,len(xa)-2)
    j=np.clip(np.searchsorted(ya,y)-1,0,len(ya)-2)
    a=(x-xa[i])/(xa[i+1]-xa[i]);b=(y-ya[j])/(ya[j+1]-ya[j])
    return ((1-a)*(1-b)*z[i,j]+a*(1-b)*z[i+1,j]
            +(1-a)*b*z[i,j+1]+a*b*z[i+1,j+1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--table',type=Path,required=True)
    p.add_argument('--trajectory',type=Path,required=True)
    p.add_argument('--hst',type=Path,required=True)
    p.add_argument('--cycle',type=int,default=22540)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if sha(a.table)!=EXPECTED_TABLE_SHA:raise ValueError('opacity table hash mismatch')
    entry=next(r for r in csv.DictReader(a.trajectory.open()) if int(r['cycle'])==a.cycle)
    true_time=float(entry['time_code'])
    history=np.loadtxt(a.hst)
    index=int(np.argmin(abs(history[:,0]-true_time)))
    if abs(history[index,0]-true_time)>1e-11:raise ValueError('HST time not matched')
    dt_code=float(history[index,1]);dt_s=dt_code*TIME_UNIT
    with h5py.File(a.table) as h:
        lr=h['axes/log10_density'][:];lt=h['axes/log10_temperature'][:]
        lkr=h['kappa/log10_rosseland'][:]
    q_all=[];levels_all=[];clamped=0;min_rho=math.inf;max_rho=0
    with h5py.File(a.snapshot) as h:
        names=[n.decode() if isinstance(n,bytes) else str(n)
               for n in h.attrs['VariableNames']]
        rho_idx=names.index('rho_cgs');T_idx=names.index('Tgas_K')
        nblock=h['Levels'].shape[0]
        for start in range(0,nblock,64):
            stop=min(start+64,nblock)
            rho=np.asarray(h['hydro'][rho_idx,start:stop,:,:,:],float)
            T=np.asarray(h['hydro'][T_idx,start:stop,:,:,:],float)
            dx=np.asarray(h['x1f'][start:stop,1]-h['x1f'][start:stop,0],float)
            if not np.all(np.isfinite(rho)) or not np.all(np.isfinite(T)) or np.min(rho)<=0 or np.min(T)<=0:
                raise ValueError('invalid snapshot thermodynamic fields')
            min_rho=min(min_rho,float(rho.min()));max_rho=max(max_rho,float(rho.max()))
            x=np.log10(rho).ravel();y=np.log10(T).ravel()
            clamped+=int(np.count_nonzero((x<lr[0])|(x>lr[-1])|(y<lt[0])|(y>lt[-1])))
            if clamped:raise ValueError('table-domain violation')
            logkr=log_bilinear(x,y,lr,lt,lkr)
            kap=10**logkr
            dx_cells=np.broadcast_to(dx[:,None,None,None],rho.shape).ravel()*LENG_UNIT
            q=C*dt_s/(3*rho.ravel()*kap*dx_cells*dx_cells)
            if not np.all(np.isfinite(q)) or np.min(q)<=0:raise ValueError('invalid q')
            q_all.append(q.astype(np.float32))
            levels=np.asarray(h['Levels'][start:stop],int)
            levels_all.append(np.repeat(levels,rho.shape[1]*rho.shape[2]*rho.shape[3]).astype(np.int16))
    q=np.concatenate(q_all).astype(float);lev=np.concatenate(levels_all)
    percentiles=[0,1,5,10,25,50,75,90,95,99,99.9,100]
    summary=dict(cycle=a.cycle,source_job=entry['job'],time_code=true_time,
                 hdf_time_float32=float(h5py.File(a.snapshot).attrs['Time']),
                 dt_code=dt_code,dt_seconds=dt_s,cells=int(q.size),
                 levels=int(lev.min()),max_level=int(lev.max()),
                 q_definition='c dt/(3 rho kappa_R dx^2); upper bound for lambda<=1/3',
                 q_percentiles={str(k):float(np.percentile(q,k)) for k in percentiles},
                 rho_range_g_cm3=[min_rho,max_rho],table_domain_violations=clamped,
                 snapshot_sha256=sha(a.snapshot),table_sha256=sha(a.table),
                 hst_sha256=sha(a.hst))
    (a.out/'wor222_collapse_diffusion_proxy_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (a.out/'wor222_collapse_diffusion_proxy_by_level.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['level','cells','q_p50','q_p90','q_p99','q_max'])
        for level in np.unique(lev):
            sub=q[lev==level];w.writerow([level,len(sub),*np.percentile(sub,[50,90,99,100])])
    print(json.dumps(summary['q_percentiles'],indent=2))


if __name__=='__main__':main()
