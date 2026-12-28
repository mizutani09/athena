#!/usr/bin/env python3
"""Summarize frozen closure accuracy and evolved density self-convergence."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


base=Path(__file__).resolve().parent
frozen=list(csv.DictReader((base/'frozen_plm.csv').open()))
evolved=list(csv.DictReader((base/'xd_results'/'xd_owner_comparison.csv').open()))
methods=('A','B','E_owner_ghost','D')
colors=('#4c78a8','#f58518','#54a24b','#e45756')
fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
xs=np.arange(len(methods))

errors=[]
for method in methods:
    source='C' if method=='E_owner_ghost' else method
    row=next(r for r in frozen if r['field']=='oblique_3_4'
             and float(r['rmax'])==100 and int(r['n'])==192
             and r['axis']=='x' and r['method']==source
             and r['coefficient']=='lambda' and r['region']=='block_face'
             and r['side'] in ('L','common'))
    errors.append(float(row['L1']))
axes[0].bar(xs,errors,color=colors)
axes[0].set(xticks=xs,xticklabels=('A','B','E (= C)','D'),yscale='log',
            ylabel=r'boundary $\lambda$ L1 error',
            title='Frozen oblique field, $R_{max}=100$, N=192')

width=.35
for j,contrast in enumerate(('r3_short','r100_short')):
    values=[]
    for method in methods:
        row=next(r for r in evolved if r['contrast']==contrast
                 and r['quantity']=='rho'
                 and r['left']==f'{contrast}_64_16_{method}'
                 and r['right']==f'{contrast}_128_32_{method}_restricted')
        values.append(float(row['L1']))
    axes[1].bar(xs+(j-.5)*width,values,width=width,
                label=r'$R_{max}\approx3$' if j==0 else r'$R_{max}\approx100$',
                color=[colors[i] for i in range(len(methods))],
                alpha=1 if j==0 else .5,hatch='' if j==0 else '//')
axes[1].set(xticks=xs,xticklabels=('A','B','E (= C)','D'),yscale='log',
            ylabel='density L1 difference (code units)',
            title='Evolved 64 vs restricted 128, $t=10^{-4}$')
axes[1].legend(fontsize=8)
for ax in axes:
    ax.grid(axis='y',alpha=.25)
    ax.set_axisbelow(True)
fig.savefig(base/'owner_method_overview.png',dpi=180)
