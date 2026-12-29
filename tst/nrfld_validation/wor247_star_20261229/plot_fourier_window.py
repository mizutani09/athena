#!/usr/bin/env python3
"""Show the narrow R/velocity region where C2/C3 amplify Nyquist noise."""
import csv
import matplotlib.pyplot as plt
from run_fixed import HERE

rows=list(csv.DictReader((HERE/'fourier_spectral_radius.csv').open()))
fig,axs=plt.subplots(1,2,figsize=(9,3.5))
for mode,style in (('C1','o-'),('C2','s-'),('C3','^-')):
    data=sorted((r for r in rows if r['mode']==mode and int(r['wave'])==64
        and float(r['R0'])==10 and float(r['velocity'])<=0
        and float(r.get('amp','1e-7'))==1e-7
        and float(r.get('dt_scale','1'))==1
        and int(r.get('xorder','2'))==2),key=lambda r:abs(float(r['velocity'])))
    axs[0].plot([abs(float(r['velocity'])) for r in data],
                [float(r['spectral_radius']) for r in data],style,label=mode)
    data=sorted((r for r in rows if r['mode']==mode and int(r['wave'])==64
        and float(r['velocity'])==-.87
        and float(r.get('amp','1e-7'))==1e-7
        and float(r.get('dt_scale','1'))==1
        and int(r.get('xorder','2'))==2),key=lambda r:float(r['R0']))
    axs[1].plot([float(r['R0']) for r in data],
                [float(r['spectral_radius']) for r in data],style,label=mode)
for ax in axs:ax.axhline(1,color='k',lw=.7);ax.grid(alpha=.2)
axs[0].set(xlabel='$|u_0|$',ylabel='one-step spectral radius',
           title='$R_0=10$, Nyquist mode')
axs[1].set(xlabel='$R_0$',title='$u_0=-0.87$, Nyquist mode',xlim=(0,30))
axs[0].legend()
fig.tight_layout();fig.savefig(HERE/'fourier_transition_window.pdf')
fig.savefig(HERE/'fourier_transition_window.png',dpi=180)
