#!/usr/bin/env python3
"""Evolve the unstable Nyquist eigenvector for 1000 full RK2 steps."""
import csv
import json
from pathlib import Path
import subprocess
import h5py
import matplotlib.pyplot as plt
import numpy as np
from run_fixed import HERE, ROOT, read_profile

rho,p,Er,u=.5,.189,.794,-.87
nx,wave,steps=128,64,1000
source=list(csv.DictReader((HERE/'fourier_spectral_radius.csv').open()))
reference=next(x for x in source if float(x['R0'])==10 and x['mode']=='C2'
    and int(x['wave'])==64 and float(x.get('amp','1e-7'))==1e-7
    and float(x.get('dt_scale','1'))==1.
    and int(x.get('xorder','2'))==2)
mat=np.array(json.loads(reference['matrix_real']))+1j*np.array(json.loads(reference['matrix_imag']))
vals,vecs=np.linalg.eig(mat);v=vecs[:,np.argmax(abs(vals))]
weights=np.real(v/v[1]);assert abs(weights[1]-1)<1e-12
inp=(HERE/'input_fixed.in').read_text()
inp=inp.replace('<problem>','<problem>\nwor247_fourier_basis = true\n'
    'wor247_component = 4\nwor247_basis_velocity = -0.87\n'
    'wor247_weight_rho = 0\nwor247_weight_velocity = 0\n'
    'wor247_weight_pressure = 0\nwor247_weight_Er = 0')
inp=inp.replace('wor247_linear = true','wor247_linear = false')
rows=[]
fig,ax=plt.subplots(figsize=(6.3,3.6))
for mode,color in (('C1','tab:blue'),('C2','tab:orange'),('C3','tab:green')):
    folder=HERE/'raw'/f'fourier_long_R10_{mode}'
    folder.mkdir(parents=True,exist_ok=True)
    inputfile=folder/'input.in';inputfile.write_text(inp)
    cmd=['mpirun','-np','2',str(ROOT/'bin/athena'),'-i',str(inputfile),'-d',str(folder),
         f'job/problem_id=fourier_long_{mode}',
         'mesh/nx1=128','mesh/nx2=4','mesh/nx3=4',
         'mesh/x2min=0','mesh/x2max=.03125',
         'mesh/x3min=0','mesh/x3max=.03125',
         'meshblock/nx1=4','meshblock/nx2=4','meshblock/nx3=4',
         'output2/x2_slice=.015625','output2/x3_slice=.015625',
         'output3/x2_slice=.015625','output3/x3_slice=.015625',
         'output2/dcycle=100','output3/dcycle=100000',
         'time/nlim=1000','time/tlim=1','time/cfl_number=.08',
         f'problem/rho0={rho}',f'problem/p0={p}',
         f'problem/wor239_erad0={Er}',f'problem/wor247_basis_velocity={u}',
         'problem/wor247_component=4','problem/amp=1e-7',
         f'problem/num_wave={wave}',
         'problem/wor247_fixed_dt=7.8125e-5',
         'fld/wor247_fixed_r0=10',f'fld/radiation_star_state={mode}',
         *[f'problem/{name}={weight}' for name,weight in zip(
             ('wor247_weight_rho','wor247_weight_velocity',
              'wor247_weight_pressure','wor247_weight_Er'),weights)]]
    (folder/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
    with (folder/'run.log').open('w') as out:
        cp=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
    if cp.returncode or 'FATAL ERROR' in (folder/'run.log').read_text():
        raise RuntimeError(folder)
    files=sorted(folder.glob('*.prim_x_slice.*.athdf'))
    mode_row=next(x for x in source if float(x['R0'])==10 and x['mode']==mode
        and int(x['wave'])==64 and float(x.get('amp','1e-7'))==1e-7
        and float(x.get('dt_scale','1'))==1.
        and int(x.get('xorder','2'))==2)
    mm=np.array(json.loads(mode_row['matrix_real']))+1j*np.array(json.loads(mode_row['matrix_imag']))
    coeff0=None
    for path in files:
        idx=int(path.name.split('.')[-2]);k=100*idx
        _,q,t=read_profile(path)
        fields=np.stack((q[0],q[2],q[1],q[5]))
        coeff=np.fft.fft(fields,axis=1)[:,wave]
        if coeff0 is None:coeff0=coeff
        predicted=np.linalg.matrix_power(mm,k)@coeff0
        gain=float(np.linalg.norm(coeff)/np.linalg.norm(coeff0))
        pred=float(np.linalg.norm(predicted)/np.linalg.norm(coeff0))
        rows.append(dict(mode=mode,iteration=k,time=t,gain=gain,
                         predicted_gain=pred,
                         prediction_rel_error=float(np.linalg.norm(coeff-predicted)
                            /np.linalg.norm(coeff0))))
    sub=[r for r in rows if r['mode']==mode]
    ax.plot([r['iteration'] for r in sub],[r['gain'] for r in sub],
            'o-',color=color,label=mode)
    ax.plot([r['iteration'] for r in sub],[r['predicted_gain'] for r in sub],
            '--',color=color,alpha=.6)
    print(mode,'final gain',sub[-1]['gain'],'predicted',sub[-1]['predicted_gain'],flush=True)
with (HERE/'fourier_long_validation.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
ax.axhline(1,color='k',lw=.6);ax.set(xlabel='RK2 steps',ylabel='Nyquist Fourier norm / initial norm')
ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(HERE/'fourier_long_validation.pdf')
fig.savefig(HERE/'fourier_long_validation.png',dpi=180)
