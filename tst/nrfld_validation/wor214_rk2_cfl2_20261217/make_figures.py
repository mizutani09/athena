#!/usr/bin/env python3
"""Plot CFL-controlled RK2 convergence from the matched CSV."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE/'cfl2_comparison.csv').open() as f:
    ROWS = list(csv.DictReader(f))
NS = np.array((64,128,256,512))
MODES = [('strong','fast'),('strong','slow'),('weak','fast'),('weak','slow')]
COLORS = {'standard':'#0072B2','reduced':'#D55E00'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,
                     'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':7.5,
                     'xtick.labelsize':8,'ytick.labelsize':8,
                     'lines.linewidth':1.7,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,
                     'savefig.dpi':300})


def series(case, mode, label):
    chosen = [r for r in ROWS if r['case']==case and r['mode']==mode
              and (r['source_series']==label or
                   (label=='reduced' and r['source_series']=='reduced_reused'))]
    chosen.sort(key=lambda r:int(r['nx']))
    assert [int(r['nx']) for r in chosen]==list(NS), (case,mode,label)
    return chosen


def save(fig, name):
    for ext in ('pdf','png'):
        fig.savefig(HERE/f'{name}.{ext}',bbox_inches='tight')
    plt.close(fig)


def convergence(metric, scale, ylabel, name):
    fig,axs=plt.subplots(2,2,figsize=(7.15,5.15),layout='constrained')
    for ax,(case,mode) in zip(axs.flat,MODES):
        for label,caption,marker in [('standard',r'CFL = 0.2','o'),
                                     ('reduced',r'CFL $\propto N^{-1}$','s')]:
            rr=series(case,mode,label)
            values=scale*np.abs(np.array([float(r[metric]) for r in rr]))
            ax.plot(NS,values,marker=marker,ms=4.1,
                    color=COLORS[label],label=caption,zorder=3)
            guide=values[0]*(NS/64)**(-1 if label=='standard' else -2)
            ax.plot(NS,guide,'--',lw=.95,color=COLORS[label],alpha=.55,zorder=1)
        ax.set(xlabel='cells per wavelength',ylabel=ylabel,
               title=f'{case.capitalize()} radiation · {mode}',xlim=(55,590))
        ax.set_xscale('log',base=2);ax.set_yscale('log')
        ax.set_xticks(NS,[str(n) for n in NS]);ax.grid(alpha=.16,which='both')
    axs[0,0].legend(frameon=False)
    fig.text(.5,-.013,r'Dashed lines: $N^{-1}$ and $N^{-2}$ guides anchored at N=64',
             ha='center',fontsize=7.5)
    save(fig,name)


convergence('gamma_relative_error',100,'damping-rate excess [%]',
            'figure_cfl2_damping')
convergence('phase_speed_relative_error',100,'absolute phase-speed error [%]',
            'figure_cfl2_phase')

fig,ax=plt.subplots(figsize=(3.6,2.7),layout='constrained')
for label,caption,marker in [('standard','CFL = 0.2','o'),
                             ('reduced',r'CFL $\propto N^{-1}$','s')]:
    rr=series('strong','fast',label)
    values=np.array([float(r['mean_dt_code']) for r in rr])
    ax.plot(NS,values,marker=marker,ms=4.1,color=COLORS[label],label=caption)
    ax.plot(NS,values[0]*(NS/64)**(-1 if label=='standard' else -2),'--',
            lw=.95,color=COLORS[label],alpha=.55)
ax.set(xlabel='cells per wavelength',ylabel='mean timestep [code time]',
       title='Strong radiation · fast',xlim=(55,590))
ax.set_xscale('log',base=2);ax.set_yscale('log')
ax.set_xticks(NS,[str(n) for n in NS]);ax.grid(alpha=.16,which='both')
ax.legend(frameon=False)
save(fig,'figure_cfl2_actual_dt')
