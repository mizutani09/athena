#!/usr/bin/env python3
"""Compare one-step Fourier spectral radii at a common physical dt."""
import csv
import matplotlib.pyplot as plt
from run_fixed import HERE

rows=list(csv.DictReader((HERE/'fourier_spectral_radius.csv').open()))
fig,axs=plt.subplots(1,3,figsize=(11,3.3),sharey=True)
for ax,r in zip(axs,(0.,8.745,100.)):
    for mode,style in (('A','x--'),('C1','o-'),('C2','s-'),('C3','^-')):
        data=sorted((x for x in rows if float(x['R0'])==r and x['mode']==mode
                    and float(x.get('amp','1e-7'))==1e-7
                    and float(x.get('dt_scale','1'))==1.
                    and int(x.get('xorder','2'))==2),
                    key=lambda x:int(x['wave']))
        if data:ax.plot([int(x['wave'])/int(x['n']) for x in data],
                        [float(x['spectral_radius']) for x in data],
                        style,label=mode)
    ax.axhline(1,color='k',lw=.7)
    ax.set(xlabel='$k/N_x$',title=f'$R_0={r:g}$')
    ax.grid(alpha=.2)
axs[0].set_ylabel('spectral radius of one RK2 step')
axs[-1].legend(ncol=2)
fig.tight_layout();fig.savefig(HERE/'fourier_amplification_comparison.pdf')
fig.savefig(HERE/'fourier_amplification_comparison.png',dpi=180)
