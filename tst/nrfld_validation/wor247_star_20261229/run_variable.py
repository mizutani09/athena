#!/usr/bin/env python3
"""Short variable-limiter shock/expansion comparisons, identical binary and dt."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import time

import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/'inputs/radiation/athinput.nrfld_shock_tube'
SPECS={
 'transition':dict(ns=(64,128,256,512),tlim=.001,cfl=.005,kR=.01,kP=1e-20,
                   rhoR=1e-5,vl=0.,vr=0.,jump=1.),
 'streaming':dict(ns=(128,256,512),tlim=.001,cfl=.005,kR=.001,kP=1e-20,
                  rhoR=1e-5,vl=0.,vr=0.,jump=1.),
 'opacity_jump':dict(ns=(128,256,512),tlim=.001,cfl=.005,kR=.01,kP=1e-20,
                     rhoR=1e-5,vl=0.,vr=0.,jump=.05),
 'contact_transition':dict(ns=(128,256,512),tlim=.001,cfl=.005,kR=.1,
                           kP=1e-20,rhoR=1e-5,vl=0.,vr=0.,jump=1.,cutdiff=True),
 'expansion':dict(ns=(128,256),tlim=.0001,cfl=.01,kR=.01,kP=1e-20,
                  rhoR=1e-5,vl=-1e8,vr=1e8,jump=1.),
 'contrast':dict(ns=(128,256),tlim=.0001,cfl=.003,kR=.01,kP=1e-20,
                 rhoR=1e-8,vl=0.,vr=0.,jump=1.),
 'thermal':dict(ns=(128,256),tlim=.001,cfl=.005,kR=.01,kP=.1,
                rhoR=1e-5,vl=0.,vr=0.,jump=1.),
 'thermal_stiff':dict(ns=(128,),tlim=.001,cfl=.005,kR=.01,kP=1.,
                      rhoR=1e-5,vl=0.,vr=0.,jump=1.),
 'moving_no_diffusion':dict(ns=(128,256),tlim=.001,cfl=.005,kR=.001,
        kP=1e-20,rhoR=1e-5,vl=1e7,vr=1e7,jump=1.,cutdiff=True),
 'moving_diffusive':dict(ns=(128,256),tlim=.001,cfl=.005,kR=.01,
        kP=1e-20,rhoR=1e-5,vl=1e7,vr=1e7,jump=1.),
}


def load(path):
    with h5py.File(path) as f:
        x=f['x1v'][:,2:-2].ravel()
        q=f['prim'][:,:,0,0,2:-2].reshape(6,-1)
        t=float(f.attrs['Time'])
    o=np.argsort(x)
    return x[o],q[:,o],t


def run_case(case,n,mode,half=False,tag='',adaptive=False):
    spec=SPECS[case]
    name=f'{case}_N{n}_{mode}'+('_halfdt' if half else '')+tag
    folder=HERE/'raw'/name
    folder.mkdir(parents=True,exist_ok=True)
    text=BASE.read_text().replace('<fld>','<fld>\nradiation_star_state = C1\n'
        'radiation_star_diagnostics = true\ninclude_mixed_frame_terms = true\n'
        'mixed_frame_transport = true')
    text=text.replace('<problem>','<problem>\nwor239_Er0_L_code = 2\n'
        'wor239_Er0_R_code = 0.5\nwor239_fixed_dt = 1e-6\n'
        'wor247_opacity_jump_x = 0.5078125\n'
        'wor247_opacity_jump_factor = 1')
    inp=folder/'input.in';inp.write_text(text)
    width=4/n
    dt=(.00025 if case in ('expansion','contrast') else .001)/n
    if half:dt*=.5
    args=['mpirun','-np','2',str(ROOT/'bin/athena'),'-i',str(inp),'-d',str(folder),
          f'job/problem_id={name}',f'mesh/nx1={n}','mesh/nx2=4','mesh/nx3=4',
          'mesh/x2min=0',f'mesh/x2max={width}',
          'mesh/x3min=0',f'mesh/x3max={width}',
          'meshblock/nx1=4','meshblock/nx2=4','meshblock/nx3=4',
          f'output2/x2_slice={width/2}',f'output2/x3_slice={width/2}',
          f'output3/x2_slice={width/2}',f'output3/x3_slice={width/2}',
          f'output2/dt={spec["tlim"]}',f'output3/dt={spec["tlim"]}',
          'time/nlim=20000',f'time/tlim={spec["tlim"]}',
          f'time/cfl_number={.05 if adaptive else spec["cfl"]}',
          f'problem/v0_L={spec["vl"]}',f'problem/v0_R={spec["vr"]}',
          'problem/rho0_L=1e-5',f'problem/rho0_R={spec["rhoR"]}',
          'problem/T0_L=1.5e6','problem/T0_R=3e5',
          f'fld/const_opacity_P={spec["kP"]}',
          f'fld/const_opacity_R={spec["kR"]}',
          f'fld/cut_diff={str(spec.get("cutdiff",False)).lower()}',
          f'problem/wor239_fixed_dt={-1 if adaptive else dt}',
          f'problem/wor247_opacity_jump_factor={spec["jump"]}',
          f'fld/radiation_star_state={mode}']
    start=time.perf_counter()
    with (folder/'run.log').open('w') as out:
        cp=subprocess.run(['/usr/bin/time','-f','%M',
                           '-o',str(folder/'peak_rss_kb.txt'),*args],
                          stdout=out,stderr=subprocess.STDOUT)
    wall=time.perf_counter()-start
    (folder/'command.json').write_text(json.dumps(args,indent=2)+'\n')
    log=(folder/'run.log').read_text()
    success='Terminating on time limit' in log and 'FATAL ERROR' not in log and cp.returncode==0
    row=dict(case=case,n=n,mode=mode,half_dt=int(half),tlim=spec['tlim'],
        kR=spec['kR'],kP=spec['kP'],rhoR=spec['rhoR'],vl=spec['vl'],vr=spec['vr'],
        opacity_jump_factor=spec['jump'],fixed_dt=(-1 if adaptive else dt),
        success=int(success),
        wall_s=wall,run=str(folder.relative_to(HERE)),
        peak_rss_kb=int((folder/'peak_rss_kb.txt').read_text().strip())
            if (folder/'peak_rss_kb.txt').exists() else -1)
    nr=re.findall(r'\[NR\] status=(\w+) iterations=(\d+)',log)
    lin=[int(x) for x in re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+)',log)]
    steps=re.findall(r'^cycle=(\d+) time=',log,re.M)
    counts=[tuple(map(int,m)) for m in re.findall(
        r'attempts=(\d+) invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)',log)]
    transition=[tuple(map(int,m)) for m in re.findall(
        r'R5_20=(\d+) R5_20_r001=(\d+) R5_20_r01=(\d+) R5_20_r1=(\d+)',log)]
    row.update(steps=int(steps[-1]) if steps else -1,
        nr_max=max((int(it) for status,it in nr),default=-1),
        nr_bad=sum(status not in ('converged','dt_zero_initialization') for status,it in nr),
        fgmres_max=max(lin,default=-1),
        star_attempts=sum(c[0] for c in counts),
        star_fallbacks=sum(sum(c[1:]) for c in counts),
        R5_20_face_attempts=sum(c[0] for c in transition),
        R5_20_r001=sum(c[1] for c in transition),
        R5_20_r01=sum(c[2] for c in transition),
        R5_20_r1=sum(c[3] for c in transition),
        max_dt=max((float(s) for s in re.findall(r'^cycle=\d+ time=\S+ dt=(\S+)',log,re.M)),default=np.nan))
    if success:
        files=sorted(folder.glob('*.prim_x_slice.*.athdf'))
        x,q,t=load(files[-1]);_,q0,_=load(files[0])
        sigma=spec['kR']*100*np.where(x>=.5078125,spec['jump'],1.)
        R=np.abs(np.gradient(q[5],x))/(sigma*q[5])
        row.update(t_actual=t,min_rho=float(q[0].min()),min_pressure=float(q[1].min()),
            min_Er=float(q[5].min()),max_Er=float(q[5].max()),
            R_min=float(R.min()),R_max=float(R.max()),
            R_5_20_cells=int(np.count_nonzero((R>=5)&(R<=20))),
            mass_rel=float((np.mean(q[0])-np.mean(q0[0]))/np.mean(q0[0])),
            energy_rel=float((np.mean(q[1]/(5./3.-1)+.5*q[0]*q[2]**2+q[5])-
                   np.mean(q0[1]/(5./3.-1)+.5*q0[0]*q0[2]**2+q0[5]))/
                   np.mean(q0[1]/(5./3.-1)+.5*q0[0]*q0[2]**2+q0[5])))
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument('--set',choices=(*SPECS,'all','dt'),default='transition')
    p.add_argument('--force',action='store_true',
                   help='rerun and replace existing rows with this binary')
    a=p.parse_args();out=HERE/'variable_results.csv';existing={}
    if out.exists():
        for row in csv.DictReader(out.open()):existing[row['run']]=row
    cases=SPECS if a.set=='all' else ({'transition':SPECS['transition']} if a.set=='dt' else {a.set:SPECS[a.set]})
    for case,spec in cases.items():
        ns=(128,) if a.set=='dt' else spec['ns']
        for n in ns:
            for mode in ('C1','C2','C3'):
                half=a.set=='dt'; key=f'raw/{case}_N{n}_{mode}'+('_halfdt' if half else '')
                if key in existing and not a.force:continue
                row=run_case(case,n,mode,half)
                existing[key]=row
                with out.open('w',newline='') as fp:
                    w=csv.DictWriter(fp,fieldnames=list(row));w.writeheader();w.writerows(existing.values())
                print(key,'success',row['success'],'steps',row['steps'],
                    'Rmax',row.get('R_max'),'wall',round(row['wall_s'],2),flush=True)


if __name__=='__main__':main()
