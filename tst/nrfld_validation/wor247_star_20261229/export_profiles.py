#!/usr/bin/env python3
"""Export compact plotted variable-limiter states and signed differences."""
import csv
import gzip
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from run_variable import HERE, SPECS, load

selected=(('transition',512),('streaming',512),('opacity_jump',512),
          ('contact_transition',512),
          ('expansion',256),('contrast',256),('thermal',256),
          ('moving_no_diffusion',256),('moving_diffusive',256))
rows=[]
fig,axs=plt.subplots(3,2,figsize=(10,8),sharex='col')
for case,n in selected:
    paths={m:sorted((HERE/'raw'/f'{case}_N{n}_{m}').glob('*.prim_x_slice.*.athdf'))
           for m in ('C1','C2','C3')}
    if not all(paths.values()):continue
    states={m:load(p[-1]) for m,p in paths.items()}
    x,q,t=states['C1']
    spec=SPECS[case]
    sigma=spec['kR']*100*np.where(x>=.5078125,spec['jump'],1.)
    ratio=np.abs(np.gradient(q[5],x))/(sigma*q[5])
    for i,xx in enumerate(x):
        row=dict(case=case,n=n,x=xx,R_cell_estimate=ratio[i])
        for m in ('C1','C2','C3'):
            q2=states[m][1]
            row.update({f'{v}_{m}':q2[j,i] for v,j in
                        (('rho',0),('pressure',1),('velocity',2),('Er',5))})
        row['dEr_C2_C1']=states['C2'][1][5,i]-q[5,i]
        row['dEr_C3_C2']=states['C3'][1][5,i]-states['C2'][1][5,i]
        rows.append(row)
    if case in ('transition','opacity_jump','contrast'):
        row={'transition':0,'opacity_jump':1,'contrast':2}[case]
        axs[row,0].plot(x,states['C2'][1][5]-q[5],label='C2−C1')
        axs[row,0].plot(x,states['C3'][1][5]-states['C2'][1][5],label='C3−C2')
        axs[row,1].plot(x,ratio,color='tab:purple')
        axs[row,0].set(ylabel=f'{case}\n$\\Delta E_r$')
        axs[row,1].set(ylabel='$R$ (cell estimate)')
for ax in axs.flat:
    ax.set_xlim(.45,.56);ax.grid(alpha=.2)
axs[0,0].legend()
axs[-1,0].set_xlabel('x');axs[-1,1].set_xlabel('x')
fig.tight_layout();fig.savefig(HERE/'variable_spatial_differences.pdf')
fig.savefig(HERE/'variable_spatial_differences.png',dpi=180)
if rows:
    with gzip.open(HERE/'variable_profiles.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
