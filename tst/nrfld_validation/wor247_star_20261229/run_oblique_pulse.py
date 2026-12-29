#!/usr/bin/env python3
"""Opt-in 3D oblique pulse with variable limiter and common dt."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import time
import h5py
import numpy as np
from run_fixed import HERE, ROOT

BASE=(ROOT/'inputs/radiation/athinput.nrfld_advect_pulse').read_text()
BASE=BASE.replace('<problem>','<problem>\nwor247_variable_oblique_pulse = true\nwor247_planck_factor = 0\n'
    'wor247_pulse_fixed_dt = 0.005')
BASE=BASE.replace('<fld>','<fld>\nradiation_star_state = C1\n'
    'radiation_star_diagnostics = true')
BASE=BASE.replace('<time>','<output4>\nfile_type = hdf5\nid = volume\n'
    'variable = prim\ndt = 1.0\n\n<time>')


def read_volume(path,n):
    with h5py.File(path) as f:
        data=f['prim'][:]
        loc=f['LogicalLocations'][:]
        t=float(f.attrs['Time'])
    out=np.zeros((6,n,n,n))
    nz,ny,nx=data.shape[2:]
    for b,(lx,ly,lz) in enumerate(loc):
        out[:,lz*nz:(lz+1)*nz,ly*ny:(ly+1)*ny,lx*nx:(lx+1)*nx]=data[:,b]
    return out,t


def run_case(n,mode):
    folder=HERE/'raw'/f'oblique_transition_N{n}_{mode}'
    folder.mkdir(parents=True,exist_ok=True)
    inp=folder/'input.in';inp.write_text(BASE)
    dt=.16/n
    cmd=['mpirun','-np','4',str(ROOT/'bin/athena'),'-i',str(inp),'-d',str(folder),
         f'job/problem_id=oblique_transition_N{n}_{mode}',
         f'mesh/nx1={n}',f'mesh/nx2={n}',f'mesh/nx3={n}',
         'mesh/x1min=-32','mesh/x1max=32',
         'mesh/x2min=-32','mesh/x2max=32',
         'mesh/x3min=-32','mesh/x3max=32',
         'meshblock/nx1=8','meshblock/nx2=8','meshblock/nx3=8',
         'time/tlim=1','time/nlim=1000','time/cfl_number=.03',
         'output2/dt=1','output3/dt=1','output4/dt=1',
         'problem/T0=1e7','problem/T1=1.2e7',
         'problem/rho0=1.2','problem/w=8','problem/v0=2e7',
         'problem/opacity_mass_coeff=.005',
         'problem/force_lambda_one_third=false',
         'problem/wor247_planck_factor=1',
         f'problem/wor247_pulse_fixed_dt={dt}',
         'fld/fixed_flux_limiter=false','fld/cut_diff=true',
         'nrfld/nr_threshold=1e-10','nrfld/threshold=1e-10',
         f'fld/radiation_star_state={mode}']
    (folder/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
    start=time.perf_counter()
    with (folder/'run.log').open('w') as log:
        cp=subprocess.run(['/usr/bin/time','-f','%M','-o',str(folder/'rss.txt'),*cmd],
                          stdout=log,stderr=subprocess.STDOUT)
    wall=time.perf_counter()-start
    log=(folder/'run.log').read_text()
    success=(cp.returncode==0 and 'Terminating on time limit' in log
             and 'FATAL ERROR' not in log)
    row=dict(n=n,mode=mode,success=int(success),wall_s=wall,
             peak_rss_kb=int((folder/'rss.txt').read_text().strip()),
             dt=dt,run=str(folder.relative_to(HERE)))
    counts=[tuple(map(int,m)) for m in re.findall(
        r'attempts=(\d+) invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)',log)]
    transition=[tuple(map(int,m)) for m in re.findall(
        r'R5_20=(\d+) R5_20_r001=(\d+) R5_20_r01=(\d+) R5_20_r1=(\d+)',log)]
    steps=re.findall(r'^cycle=(\d+) time=',log,re.M)
    row.update(steps=int(steps[-1]) if steps else -1,
        attempts=sum(x[0] for x in counts),
        fallbacks=sum(sum(x[1:]) for x in counts),
        R5_20_faces=sum(x[0] for x in transition),
        R5_20_r001=sum(x[1] for x in transition),
        R5_20_r01=sum(x[2] for x in transition),
        R5_20_r1=sum(x[3] for x in transition))
    if success:
        paths=sorted(folder.glob('*.volume.*.athdf'))
        if len(paths)<2:raise RuntimeError(f'missing volume: {folder}')
        q,t=read_volume(paths[-1],n);q0,_=read_volume(paths[0],n)
        dx=64/n
        R=np.sqrt(sum(g*g for g in np.gradient(q[5],dx)))/(.005*1.2*q[0]*q[5])
        energy=lambda v: v[1]/(5./3.-1)+.5*v[0]*sum(v[i]**2 for i in (2,3,4))+v[5]
        row.update(t=t,min_rho=float(q[0].min()),min_pressure=float(q[1].min()),
            min_Er=float(q[5].min()),R_max=float(R.max()),
            R_5_20_cells=int(np.count_nonzero((R>=5)&(R<=20))),
            mass_rel=float((q[0].mean()-q0[0].mean())/q0[0].mean()),
            energy_rel=float((energy(q).mean()-energy(q0).mean())/energy(q0).mean()))
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,nargs='+',default=(16,32))
    a=p.parse_args();out=HERE/'oblique_results.csv';rows=[]
    if out.exists():rows=list(csv.DictReader(out.open()))
    for n in a.n:
        for mode in ('C1','C2','C3'):
            key=f'raw/oblique_transition_N{n}_{mode}'
            if any(x['run']==key and x['success']=='1' for x in rows):continue
            rows=[x for x in rows if x['run']!=key]
            row=run_case(n,mode);rows.append(row)
            with out.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
            print(key,'success',row['success'],'wall',round(row['wall_s'],2),
                  'R5-20 cells',row.get('R_5_20_cells'),flush=True)
            if row['success']!=1:raise RuntimeError(key)

if __name__=='__main__':main()
