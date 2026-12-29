#!/usr/bin/env python3
"""Regenerate compact WOR-244 comparison figures from the archived CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
COLORS = ['#3b5b92', '#da8a2c', '#48945d', '#a64a75']
LABELS = ['0: A + upwind', '1: D + upwind', '2: A + C1', '3: D + C1']


def read(name):
    return list(csv.DictReader((HERE/name).open()))


def save(fig, stem):
    fig.tight_layout()
    fig.savefig(HERE/f'{stem}.pdf')
    fig.savefig(HERE/f'{stem}.png', dpi=190)
    plt.close(fig)


def simple_wave():
    rows=read('simple_wave_errors.csv')
    fig,axs=plt.subplots(1,2,figsize=(9.0,3.5))
    for ax,field in zip(axs,['pressure','Er']):
        for case in [0,2]:
            sub=sorted((r for r in rows if r['field']==field and
                        int(r['case'])==case),key=lambda r:int(r['n']))
            ax.loglog([int(r['n']) for r in sub],
                      [float(r['l1']) for r in sub],'-o',color=COLORS[case],
                      label=LABELS[case])
        ax.set(xlabel='Uniform $N_x$',ylabel=f'{field} cell-average $L_1$ error')
        ax.grid(alpha=.25)
        ax.legend(frameon=False,fontsize=8)
    save(fig,'simple_wave_exact_errors')


def fourier():
    rows=read('fourier_spectral_radius.csv')
    rows=[r for r in rows if int(r['wave'])==64 and int(r['n'])==128
          and float(r['velocity'])==-.87 and float(r.get('amp','1e-7'))==1e-7
          and float(r.get('dt_scale','1'))==1.0 and int(r.get('xorder','2'))==2]
    fig,ax=plt.subplots(figsize=(6.1,3.6))
    for case in [0,2]:
        sub=sorted((r for r in rows if r['mode']==f'case{case}'),
                   key=lambda r:float(r['R0']))
        ax.plot([float(r['R0']) for r in sub],
                [float(r['spectral_radius']) for r in sub],'-o',
                color=COLORS[case],label=LABELS[case])
    ax.axhline(1,color='black',lw=.9)
    ax.set(xlabel='Frozen limiter $R_0$',
           ylabel='Nyquist one-step spectral radius')
    ax.grid(alpha=.25);ax.legend(frameon=False,fontsize=8)
    save(fig,'fourier_high_k_spectral_radius')


def pulse():
    rows=read('pulse_comparison.csv')
    fig,axs=plt.subplots(1,2,figsize=(9,3.5))
    for ax,amr,rep in zip(axs,[0,1],[1,1]):
        sub=[r for r in rows if int(r['amr'])==amr and int(r['rep'])==rep
             and float(r['B'])==0 and r['field']=='Er']
        pairs=['0_to_1','0_to_2','1_to_3','2_to_3','interaction']
        values=[float(next(r['l1'] for r in sub if r['pair']==p)) for p in pairs]
        ax.bar(range(5),values,color=COLORS[:4]+['#777777'])
        ax.set_xticks(range(5),['0→1','0→2','1→3','2→3','interaction'],rotation=35)
        ax.set_yscale('log')
        ax.set(title='Fixed AMR' if amr else 'Uniform',
               ylabel=r'Volume-weighted $L_1$ of $\Delta E_r$')
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Variable limiter, diffusion active, $N_x=32$, one step')
    save(fig,'pulse_factorial_early')


def performance():
    rows=read('pulse_runs.csv')
    rows=[r for r in rows if r['success']=='1' and r['n'] in ('32','64')
          and r['tlim']=='0.005' and float(r['B'] or 0)==0
          and 10<=int(r['rep'] or 0)<=14]
    if not rows:return
    fig,axs=plt.subplots(1,3,figsize=(11.4,3.4))
    for ax,(n,amr,title) in zip(axs,[(32,0,'Uniform 32$^3$'),
                                       (64,0,'Uniform 64$^3$'),
                                       (32,1,'Fixed AMR, root 32$^3$')]):
        subsets=[[float(r['wall_s']) for r in rows if int(r['n'])==n
                 and int(r['amr'])==amr and int(r['case'])==case]
                 for case in range(4)]
        ax.boxplot(subsets,tick_labels=['0','1','2','3'],showfliers=True)
        ax.set(title=title,xlabel='Case',ylabel='Full run wall time [s]')
        ax.grid(axis='y',alpha=.2)
    save(fig,'pulse_wall_time')


if __name__=='__main__':
    simple_wave();fourier();pulse();performance()
