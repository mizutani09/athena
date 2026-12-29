#!/usr/bin/env python3
"""Pairwise differences, self-convergence, and shock-structure figures."""
import csv
from pathlib import Path
import h5py
import matplotlib.pyplot as plt
import numpy as np
from run_variable import HERE, load

rows=list(csv.DictReader((HERE/'variable_results.csv').open()))
states={}
for row in rows:
    if row['success']!='1' or row['half_dt']!='0':continue
    folder=HERE/row['run']
    path=sorted(folder.glob('*.prim_x_slice.*.athdf'))[-1]
    states[row['case'],int(row['n']),row['mode']]=load(path)

metrics=[]
for (case,n,mode),(x,q,t) in states.items():
    if mode!='C1':continue
    for other in ('C2','C3'):
        key=(case,n,other)
        if key not in states:continue
        x2,q2,t2=states[key]
        assert np.allclose(x,x2) and t==t2
        for field,i in (('rho',0),('pressure',1),('velocity',2),('Er',5)):
            diff=q2[i]-q[i]
            metrics.append(dict(case=case,n=n,comparison=f'{other}-C1',
                field=field,l1=float(np.mean(abs(diff))),
                linf=float(np.max(abs(diff)))))
    other=states.get((case,n,'C3'))
    middle=states.get((case,n,'C2'))
    if other and middle:
        q2=middle[1];q3=other[1]
        for field,i in (('rho',0),('pressure',1),('velocity',2),('Er',5)):
            diff=q3[i]-q2[i]
            metrics.append(dict(case=case,n=n,comparison='C3-C2',
                field=field,l1=float(np.mean(abs(diff))),
                linf=float(np.max(abs(diff)))))

for case in sorted({x[0] for x in states}):
    ns=sorted({x[1] for x in states if x[0]==case})
    finest=ns[-1]
    for mode in ('C1','C2','C3'):
        if (case,finest,mode) not in states:continue
        xf,qf,_=states[case,finest,mode]
        for n in ns[:-1]:
            if (case,n,mode) not in states:continue
            x,q,_=states[case,n,mode]
            ratio=finest//n
            assert finest%n==0
            # Pressure and velocity are volume-averaged physical fields for
            # error comparison; this does not imply they are conserved.
            for field,i in (('rho',0),('pressure',1),('velocity',2),('Er',5)):
                fine=qf[i].reshape(n,ratio).mean(axis=1)
                d=q[i]-fine
                metrics.append(dict(case=case,n=n,comparison=f'{mode}-N{finest}',
                    field=field,l1=float(np.mean(abs(d))),
                    linf=float(np.max(abs(d)))))

with (HERE/'variable_comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)

fig,axs=plt.subplots(2,2,figsize=(10,7))
palette={'C1':'tab:blue','C2':'tab:orange','C3':'tab:green'}
for case,n in (('transition',512),('streaming',512)):
    if (case,n,'C1') not in states:continue
    ax=axs[0,0] if case=='transition' else axs[0,1]
    for mode,color in palette.items():
        x,q,_=states[case,n,mode]
        ax.plot(x,q[5],label=mode,color=color,lw=1)
    ax.set(xlim=(.46,.54),xlabel='x',ylabel='$E_r$',title=f'{case}, N={n}')
    ax.legend()
for case,style in (('transition','o-'),('streaming','s-'),('opacity_jump','^-')):
    for comp,color in (('C2-C1','tab:orange'),('C3-C2','tab:green')):
        sub=sorted((m for m in metrics if m['case']==case and m['field']=='Er'
                    and m['comparison']==comp),key=lambda m:m['n'])
        if sub:axs[1,0].loglog([m['n'] for m in sub],[m['l1'] for m in sub],
                               style,color=color,label=f'{case}: {comp}')
for mode,color in palette.items():
    sub=sorted((m for m in metrics if m['case']=='transition' and m['field']=='Er'
                and m['comparison']==f'{mode}-N512'),key=lambda m:m['n'])
    if sub:axs[1,1].loglog([m['n'] for m in sub],[m['l1'] for m in sub],
                           'o-',color=color,label=mode)
axs[1,0].set(xlabel='$N_x$',ylabel='$L_1$ difference in $E_r$')
axs[1,1].set(xlabel='$N_x$',ylabel='$L_1(E_r)$ to same-mode N512',
             title='Transition self-convergence')
axs[1,0].legend(fontsize=7);axs[1,1].legend()
for ax in axs.flat:ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(HERE/'variable_limiter_comparison.pdf')
fig.savefig(HERE/'variable_limiter_comparison.png',dpi=180)
