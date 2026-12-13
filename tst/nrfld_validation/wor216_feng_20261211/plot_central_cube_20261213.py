#!/usr/bin/env python3
"""Figures for the matched central-cube SMR verification study."""
import csv
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_central_cube_20261213 import ref_block, snapshot, uniform

here=Path(__file__).resolve().parent
root=Path('/home/kosuke/simulation/wor216_central_cube_20261213')
out=here/'results'
rows=list(csv.DictReader((out/'central_cube_20261213.csv').open()))
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
                     'mathtext.fontset':'stix','font.size':11,'axes.labelsize':11,
                     'axes.titlesize':11,'legend.fontsize':9,'lines.linewidth':1.5,
                     'lines.markersize':5,'pdf.fonttype':42})
colors={'current':'#1f77b4','littlepi':'#ff7f0e','cellavg':'#2ca02c',
        'uniform64':'#555555'}
labels={'current':'Current','littlepi':'Coarse tangent (little-Pi type)',
        'cellavg':'Coarse tangent + quadratic normal','uniform64':'Uniform N64'}
markers={'current':'o','littlepi':'s','cellavg':'^','uniform64':'D'}

fig,axs=plt.subplots(1,3,figsize=(12.2,3.5),sharey=False,constrained_layout=True)
for ax,problem,title in zip(axs,('constant','cube10','sharp_cube10'),
                            ('Uniform material','Smooth 10x material','Narrow positive pulse')):
    sub=[r for r in rows if r['problem']==problem and r['reference']=='uniform_N128']
    for method in ('current','littlepi','cellavg','uniform64'):
        pick=sorted((r for r in sub if r['method']==method),key=lambda r:int(r['root_N']))
        if not pick: continue
        xx=np.array([int(r['root_N']) for r in pick])
        yy=np.array([float(r['L1']) for r in pick])
        ax.plot(xx,yy,marker=markers[method],color=colors[method],label=labels[method])
    ax.set(title=title,xlabel='Root-grid cells per axis $N$')
    ax.set_xticks([32,64])
    ax.set_yscale('log')
    ax.grid(alpha=.25)
axs[0].set_ylabel(r'Volume-weighted $L_1(E_r)$ vs uniform $128^3$')
axs[0].legend(loc='best',frameon=False,fontsize=8)
for fmt in ('pdf','png'):
    fig.savefig(out/f'central_cube_accuracy_20261213.{fmt}',dpi=180)
plt.close(fig)

problem='cube10'
ref=uniform(snapshot(root/f'main_{problem}_uniform128_uniform',-1))
fig,ax=plt.subplots(figsize=(7.2,3.5),constrained_layout=True)
for method in ('current','littlepi','cellavg'):
    path=snapshot(root/f'main_{problem}_smr32_{method}',-1)
    points=[]
    with h5py.File(path) as h:
        for b in range(len(h['Levels'])):
            yy=.5*(h['x2f'][b,1:]+h['x2f'][b,:-1])
            zz=.5*(h['x3f'][b,1:]+h['x3f'][b,:-1])
            if not (h['x2f'][b,0] <= .5 < h['x2f'][b,-1] and
                    h['x3f'][b,0] <= .5 < h['x3f'][b,-1]):
                continue
            j=np.argmin(abs(yy-.5));k=np.argmin(abs(zz-.5))
            xx=.5*(h['x1f'][b,1:]+h['x1f'][b,:-1])
            diff=h['user_out_var'][0,b,k,j]-ref_block(ref,h,b)[k,j]
            points.extend(zip(xx,diff))
    points=sorted(points)
    ax.plot([x for x,d in points],[d for x,d in points],
            color=colors[method],label=labels[method])
for x in (.25,.75): ax.axvline(x,color='.35',ls='--',lw=.8)
ax.set(xlabel=r'$x$ at $y,z\simeq0.5$',ylabel=r'$E_r-E_{r,\mathrm{uniform128}}$ (cell averages)',
       title='Smooth 10x material, central-cube SMR (root N32)')
ax.grid(alpha=.25);ax.legend(frameon=False,fontsize=8)
for fmt in ('pdf','png'):
    fig.savefig(out/f'central_cube_slice_20261213.{fmt}',dpi=180)
plt.close(fig)
