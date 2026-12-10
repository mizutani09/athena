#!/usr/bin/env python3
"""Audit Gaussian control runs for time, positivity, Newton and conservation."""
import argparse
import csv
import re
from pathlib import Path

import h5py
import numpy as np


def audit(folder,series,layout,n,method):
    if (folder/'exit_code.txt').read_text().strip()!='0':
        raise RuntimeError(f'nonzero exit: {folder}')
    log=(folder/'stdout.log').read_text()
    nr=[x for x in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)',log)
        if x[0]!='dt_zero_initialization']
    if len(nr)!=1:raise RuntimeError(f'bad Newton count: {folder}: {nr}')
    linear=re.findall(r'\[LINEAR_FGMRES\] ([^\n]+)',log)
    if linear:
        info=dict(re.findall(r'(\w+)=([^ ]+)',linear[0]))
        linear_residual=float(info['relative_residual'])
        linear_target=float(info['target'])
        exceptional=int(info['inexact_accept']) if linear_residual>linear_target else 0
        exceptional+=int(info['precision_floor_accept'])
        norm='native true Schur relative L2'
    else:
        linear_residual=linear_target=''
        exceptional=0
        norm='production MG own defect (not Schur)' if method=='production' else ''
    hst=list((folder/'output').glob('*.hst'))
    if len(hst)!=1:raise RuntimeError(f'bad history count: {folder}')
    history=np.loadtxt(hst[0],ndmin=2)
    if len(history)!=2:raise RuntimeError(f'expected initial and final rows: {folder}')
    start,end=history
    fields=sorted((folder/'output').glob('*.athdf'))
    if len(fields)!=2:raise RuntimeError(f'expected initial and final HDF: {folder}')
    with h5py.File(fields[-1]) as f:
        names=[x.decode() for x in f.attrs['VariableNames']]
        er=np.asarray(f['user_out_var'][names.index('Er')],dtype=float)
        rho=np.asarray(f['user_out_var'][names.index('rho_profile')],dtype=float)
        hdf_time=float(f.attrs['Time'])
    mass_change=(end[2]-start[2])/start[2]
    rad_change=(end[11]-start[11])/start[11]
    return dict(series=series,layout=layout,n=n,method=method,
                final_time=float(end[0]),hdf_final_time=hdf_time,
                time_match=abs(end[0]-hdf_time)<1e-12,
                min_Er=float(np.min(er)),min_rho=float(np.min(rho)),
                mass_relative_change=mass_change,
                Er_volume_relative_change=rad_change,
                newton_status=nr[0][0],newton_iterations=int(nr[0][1]),
                linear_norm=norm,first_linear_residual=linear_residual,
                first_linear_target=linear_target,
                exceptional_over_target_acceptance=exceptional,
                pass_audit=bool(np.min(er)>0 and np.min(rho)>0 and
                    nr[0][0]=='converged' and abs(mass_change)<1e-11 and
                    abs(rad_change)<1e-11 and exceptional==0))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--control-root',type=Path,required=True)
    ap.add_argument('--control-c-root',type=Path,required=True)
    ap.add_argument('--mg-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();rows=[]
    for series in ['B','C']:
        root=a.control_root if series=='B' else a.control_c_root
        for n in [64,128,256]:
            folder=root/f'gaussian_{series}_uniform_n{n}'
            for method in ['none','mg','reference']:
                rows.append(audit(folder/method,series,'uniform',n,method))
    for layout in ['uniform','amr']:
        for n in [64,128,256]:
            folder=a.mg_root/f'gaussian_{layout}_n{n}'
            for method in ['diagnostic','production']:
                rows.append(audit(folder/method,'A-MG',layout,n,method))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    print('runs',len(rows),'pass',sum(r['pass_audit'] for r in rows),
          'max |mass|',max(abs(r['mass_relative_change']) for r in rows),
          'max |Er|',max(abs(r['Er_volume_relative_change']) for r in rows),
          'min Er',min(r['min_Er'] for r in rows))


if __name__=='__main__':main()
