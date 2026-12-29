#!/usr/bin/env python3
"""Plot fixed-coefficient eigenwave error and isolated variant differences."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from run_fixed import HERE

rows=list(csv.DictReader((HERE/'fixed_results.csv').open()))
fig,axs=plt.subplots(1,3,figsize=(12,3.5))
colors=dict(C1='tab:blue',C2='tab:orange',C3='tab:green')
for mode in colors:
    subset=sorted((x for x in rows if x['R0']=='8.745'
                    and x['u_over_c']=='0.5' and x['family']=='1'
                    and x['mode']==mode and 'halfdt' not in x['run']),
                  key=lambda x:int(x['n']))
    n=np.array([int(x['n']) for x in subset])
    if len(n)<4: continue
    e=np.array([float(x['l1_Er']) for x in subset])
    phase=np.array([abs(float(x['phase_error'])) for x in subset])
    axs[0].loglog(n,e,'o-',label=mode,color=colors[mode])
    axs[1].loglog(n,phase,'o-',label=mode,color=colors[mode])
    print(mode, 'Er order',np.log(e[:-1]/e[1:])/np.log(2))
base={(x['R0'],x['u_over_c'],x['family'],x['n'],x['mode']):x for x in rows
      if 'halfdt' not in x['run']}
for r in (0.,1.,3.,8.745,10.,100.):
    xs=[]; exponent=[];speed=[]
    for n in (64,128):
        a=base.get((str(r),'0.5','1',str(n),'C1'))
        b=base.get((str(r),'0.5','1',str(n),'C2'))
        c=base.get((str(r),'0.5','1',str(n),'C3'))
        if a and b and c:
            xs.append(r);exponent.append(abs(float(b['l1_Er'])-float(a['l1_Er'])))
            speed.append(abs(float(c['l1_Er'])-float(b['l1_Er'])))
    if xs:
        axs[2].scatter(xs,[max(v,1e-18) for v in exponent],c='tab:orange',marker='o')
        axs[2].scatter(xs,[max(v,1e-18) for v in speed],c='tab:green',marker='^')
axs[2].scatter([],[],c='tab:orange',marker='o',label='C2−C1: exponent')
axs[2].scatter([],[],c='tab:green',marker='^',label='C3−C2: speed')
axs[2].set(xlabel=r'$R_0$',ylabel='absolute difference in $L_1(E_r)$')
axs[2].set_yscale('log')
axs[0].set(xlabel='$N_x$',ylabel=r'$L_1(E_r)$')
axs[1].set(xlabel='$N_x$',ylabel='density phase error [rad]')
for ax in axs[:2]:ax.legend()
axs[2].legend(fontsize=8)
for ax in axs:ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(HERE/'fixed_eigenwave_comparison.pdf')
fig.savefig(HERE/'fixed_eigenwave_comparison.png',dpi=180)
