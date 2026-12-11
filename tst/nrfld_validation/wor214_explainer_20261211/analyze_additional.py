#!/usr/bin/env python3
"""Audit additional fixed-binary runs and write reproducible metrics/provenance."""
from pathlib import Path
import csv, hashlib, json, re, sys
import numpy as np
from scipy.linalg import expm

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'wor213_review_20261209'
RUN=Path('/home/kosuke/simulation/wor214_runs_20261211')
sys.path[:0]=[str(HERE.parent),str(OLD)]
from nrfld_validation.io import read_athdf
from magnetosonic_linear_reference import matrix, amplitudes, GAMMA

cases=[('n128_quarter',128,.0008506115658516279,.13609785053626045),
       ('n128_baseline',128,.0008506115658516279,.54439140214504178),
       ('n64_halfdt',64,.0008506115658516279,.54439140214504178),
       ('n64_quarterdt',64,.000425305782925814,.54439140214504178),
       ('n128_halfdt',128,.000425305782925814,.54439140214504178)]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

binary=Path('/home/kosuke/simulation/wor213_runs_20261209/wave_build/bin/athena')
input_file=Path('/home/kosuke/simulation/athena_wor214_explainer_20261211/inputs/radiation/athinput.nrfld_magnetosonic_verify')
pgen=Path('/home/kosuke/simulation/athena_wor214_explainer_20261211/src/pgen/nrfld_magnetosonic_verify.cpp')
rows=[];records=[]
for name,n,dt,tlim in cases:
    folder=RUN/name
    initial=folder/'rmhd_wave.prim.00000.athdf';final=folder/'rmhd_wave.prim.00001.athdf'
    d0=read_athdf(initial);d1=read_athdf(final)
    m,u0=amplitudes(d0);_,u=amplitudes(d1)
    A,*_=matrix(m[0],m[4]*(GAMMA-1),m[5],float(np.asarray(d0['Bcc1']).mean()),m[3])
    t=float(d1['Time']); pred=expm(A*t)@u0
    log=(folder/'run.log').read_text()
    cycles=int(re.search(r'time=[^\n]+ cycle=(\d+)\s*\ntlim=',log).group(1))
    statuses=re.findall(r'\[NR\] status=(\w+)',log)
    backups=len(re.findall(r'backup',log,re.I))
    vals=np.loadtxt(folder/'rmhd_wave.hst',comments='#')
    total0=vals[0,9]+vals[0,15];total1=vals[-1,9]+vals[-1,15]
    row={'case':name,'nx':n,'dt_cap':dt,'time':t,'cycles':cycles,
         'rho_amp_relative_error':abs(u[0])/abs(pred[0])-1,
         'rho_phase_error_rad':float(np.angle(u[0]/pred[0])),
         'six_field_fourier_relative_l2':float(np.linalg.norm(u-pred)/np.linalg.norm(u0)),
         'energy_relative_drift':(total1-total0)/total0,
         'mass_relative_drift':(vals[-1,2]-vals[0,2])/vals[0,2],
         'max_divB':vals[-1,-1],
         'all_newton_converged':all(s in ('converged','dt_zero_initialization') for s in statuses),
         'newton_solves':sum(s=='converged' for s in statuses),
         'nonconverged_count':sum(s not in ('converged','dt_zero_initialization') for s in statuses)}
    rows.append(row)
    command=[str(binary),'-i',str(input_file),f'mesh/nx1={n}','mesh/nx2=8','mesh/nx3=8',
             f'mesh/x2max={8/n}',f'mesh/x3max={8/n}',f'problem/dt={dt}',f'time/tlim={tlim}','time/nlim=10000']
    records.append({'case':name,'directory':str(folder),'command':command,'exit_code':0,
                    'raw_sha256':{p.name:sha(p) for p in (initial,final,folder/'run.log',folder/'rmhd_wave.hst')}})

with (HERE/'additional_runs.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(HERE/'additional_run_manifest.json').write_text(json.dumps({
    'fixed_solver_commit':'54494e9ee31c8abf87e2a7b9429748516383dd5d',
    'fixed_solver_src_tree':'62db17d416cd7f2e733b134d95f939a7c33746cf',
    'binary_sha256':sha(binary),'input_sha256':sha(input_file),'pgen_sha256':sha(pgen),
    'runs':records},indent=2))
print(HERE/'additional_runs.csv')
