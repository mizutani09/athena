#!/usr/bin/env python3
"""Regenerate direct-face accuracy and diagnostic-cost comparison figures."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
out = here / 'results'
with (out / 'direct_face_main_20261212.csv').open() as stream:
    main = list(csv.DictReader(stream))
with (out / 'direct_face_costs_20261212.csv').open() as stream:
    cost = list(csv.DictReader(stream))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.labelsize':10,'axes.titlesize':10,
                     'legend.fontsize':8,'lines.linewidth':1.6,
                     'lines.markersize':5,'pdf.fonttype':42})
methods = ('current','cellavg_pi','cubic','direct')
labels = ('Current','Cell-average Pi','Cubic ghost','Direct face')
colors = ('C0','C2','C3','C4')
fig,axes = plt.subplots(1,2,figsize=(9.6,3.6),sharey=False)
for ax, problem, title, coarse in zip(axes,('constant','varcoeff10'),
                                     ('Constant opacity','Variable opacity (10x)'),
                                     (8.28686408e-6,3.72561526e-5)):
    values=[float(next(r['L1_vs_N128'] for r in main if r['problem']==problem
                       and r['method']==m and r['post_schur_smooth']=='0')) for m in methods]
    ax.bar(range(4),values,color=colors)
    ax.axhline(coarse,color='0.25',linestyle='--',label='Uniform N32')
    ax.set_xticks(range(4),labels,rotation=25,ha='right')
    ax.set(title=title,ylabel='Volume-weighted $E_r$ $L_1$ vs uniform N128')
    ax.grid(axis='y',alpha=.2)
    ax.legend()
fig.tight_layout()
for ext in ('pdf','png'):
    fig.savefig(out/f'figure_direct_face_accuracy_20261212.{ext}',
                dpi=180,bbox_inches='tight')
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(9.6,3.7))
for ax,problem,title in zip(axes,('constant','varcoeff10'),
                             ('Constant opacity','Variable opacity (10x)')):
    rows=sorted((r for r in cost if r['group']=='post_sweep'
                 and r['problem']==problem),key=lambda r:int(r['post_schur_smooth']))
    x=np.array([int(r['post_schur_smooth']) for r in rows])
    newton=np.array([int(r['newton_iterations']) for r in rows])
    fg=np.array([int(r['fgmres_iterations']) for r in rows])
    ax.plot(x,newton,'o-',color='C0',label='Newton solves')
    ax.plot(x,fg,'s-',color='C3',label='Total FGMRES iterations')
    ax.set(xlabel='Post-Schur correction sweeps',ylabel='Count over 12 steps',title=title)
    ax.set_xticks(x)
    ax.grid(alpha=.25)
    ax.legend()
fig.tight_layout()
for ext in ('pdf','png'):
    fig.savefig(out/f'figure_direct_face_post_smooth_20261212.{ext}',
                dpi=180,bbox_inches='tight')
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(9.6,3.5),sharey=True)
for ax,problem,title in zip(axes,('constant','varcoeff10'),
                             ('Constant opacity','Variable opacity (10x)')):
    samples=defaultdict(list)
    for r in cost:
        if r['group']=='timing' and r['problem']==problem:
            samples[r['method']].append(float(r['wall_seconds_with_startup']))
    centers=[np.median(samples[m]) for m in methods]
    lower=[c-min(samples[m]) for c,m in zip(centers,methods)]
    upper=[max(samples[m])-c for c,m in zip(centers,methods)]
    ax.errorbar(range(4),centers,yerr=[lower,upper],fmt='o',capsize=3,color='0.2')
    ax.set_xticks(range(4),labels,rotation=25,ha='right')
    ax.set(title=title,ylabel='Elapsed seconds / 12 steps (incl. startup)')
    ax.grid(axis='y',alpha=.25)
fig.tight_layout()
for ext in ('pdf','png'):
    fig.savefig(out/f'figure_direct_face_timing_20261212.{ext}',
                dpi=180,bbox_inches='tight')
plt.close(fig)
