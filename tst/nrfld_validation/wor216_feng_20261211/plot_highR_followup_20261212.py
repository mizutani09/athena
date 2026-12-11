#!/usr/bin/env python3
"""Recreate high-R error localization and stencil-oracle figures."""
from __future__ import annotations
import csv
import importlib.util
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
out=here/'results'
spec=importlib.util.spec_from_file_location('base',here/'analyze_highR_reference.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.labelsize':10,'axes.titlesize':10,
                     'legend.fontsize':8,'lines.linewidth':1.6,
                     'lines.markersize':5,'pdf.fonttype':42})

uniform=Path('/home/kosuke/simulation/wor216_feng_runs_20261211/variable_limiter_highR_uniform')
follow=Path('/home/kosuke/simulation/wor216_highR_followup_20261212')
cubic=Path('/home/kosuke/simulation/wor216_highR_cubic_20261212/main')
ref128=base.uniform_array(uniform/'n128',128)

def profile(directory,label):
    path=sorted(directory.glob('*.fields.*.athdf'))[-1]
    acc=defaultdict(lambda:[0.,0.,0.])
    with h5py.File(path) as h:
        names=[v.decode() if isinstance(v,bytes) else v for v in h.attrs['VariableNames']]
        idx=names.index('Er')
        for b in range(len(h['Levels'])):
            value=np.asarray(h['user_out_var'][idx,b])
            reference=base.average_to_block(ref128,128,h,b)
            diff=value-reference
            edges=[np.asarray(h[f'x{i}f'][b]) for i in (1,2,3)]
            vol=np.prod([e[1]-e[0] for e in edges])
            for i,x in enumerate((edges[0][1:]+edges[0][:-1])/2):
                key=round(float(x),12)
                acc[key][0]+=float(np.abs(diff[:,:,i]).sum()*vol)
                acc[key][1]+=float(diff[:,:,i].sum()*vol)
                acc[key][2]+=float(diff[:,:,i].size*vol)
    return [dict(case=label,x=x,mean_absolute_error=a/v,
                 mean_signed_error=s/v,cell_width=v/(1.75*1.75))
            for x,(a,s,v) in sorted(acc.items())]

cases=[('Uniform N32',uniform/'n32'),
       ('Current',cubic/'current'),
       ('Normal quadratic only',follow/'normal_only'),
       ('Normal + coarse tangent',cubic/'cellavg_pi'),
       ('Cubic 2C+2F',cubic/'cubic')]
rows=[r for label,dir in cases for r in profile(dir,label)]
with (out/'highR_error_profile_20261212.csv').open('w',newline='') as stream:
    w=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(rows)

with (out/'athena_highR_cubic_20261212.csv').open() as stream:
    cubic_rows={r['case']:r for r in csv.DictReader(stream)}
with (out/'athena_highR_followup_20261212.csv').open() as stream:
    follow_rows={r['case']:r for r in csv.DictReader(stream)}
with (out/'athena_highR_uniform_reference.csv').open() as stream:
    old_rows={r['case']:r for r in csv.DictReader(stream)}

fig,axs=plt.subplots(1,2,figsize=(10.6,3.8))
labels=['Uniform N32','Current','Normal quadratic only',
        'Normal + coarse tangent','Cubic 2C+2F','Uniform N64']
values=[float(old_rows['uniform_N32']['L1_vs_N128']),
        float(cubic_rows['current']['L1_vs_N128']),
        float(follow_rows['normal_only']['L1_vs_N128']),
        float(cubic_rows['cellavg_pi']['L1_vs_N128']),
        float(cubic_rows['cubic']['L1_vs_N128']),
        float(old_rows['uniform_N64']['L1_vs_N128'])]
colors=['0.45','C0','C1','C2','C3','0.15']
axs[0].bar(np.arange(len(labels)),values,color=colors)
axs[0].set_xticks(np.arange(len(labels)),labels,rotation=35,ha='right',fontsize=8)
axs[0].set(ylabel='Volume-weighted absolute $L_1$ in $E_r$',
           title=r'Nonlinear FLD, $R\sim1$–3; vs uniform N128')
axs[0].grid(axis='y',alpha=.2)
for label,color in zip(labels[0:5],colors[0:5]):
    data=[r for r in rows if r['case']==label]
    axs[1].plot([r['x'] for r in data],
                [r['mean_absolute_error'] for r in data],
                color=color,label=label)
axs[1].axvspan(.25,.75,color='0.85',alpha=.25,label='Refined slab')
for x in (.25,.75):axs[1].axvline(x,color='0.4',linestyle='--',linewidth=1)
axs[1].set(xlabel='$x$',ylabel='Mean absolute $E_r$ error over $y,z$',
           yscale='log',title='Where the error occurs')
axs[1].grid(True,alpha=.2)
axs[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(out/'figure_highR_interface_ablation_20261212.pdf',bbox_inches='tight')
fig.savefig(out/'figure_highR_interface_ablation_20261212.png',dpi=180,bbox_inches='tight')
plt.close(fig)

with (out/'highR_face_oracle_20261212.csv').open() as stream:
    oracle=list(csv.DictReader(stream))
methods=['current_LIF_Delta','littlePi_coarse_tangent','QIF_Pi_point',
         'QIF_Pi_cell_average','QIF_Lambda_point',
         'Zhang_p2_coarse_only','cubic_2coarse_2fine',
         'cubic_direct_face_flux']
fig,ax=plt.subplots(figsize=(6.4,4.0))
for method in methods:
    data=sorted((r for r in oracle if r['method']==method
                 and r['closure']=='exact_center'),key=lambda r:int(r['root_n']))
    ax.loglog([int(r['root_n']) for r in data],
              [float(r['mean_abs_flux_error']) for r in data],
              marker='o',label=method.replace('_',' '))
ax.set(xlabel='Root-grid cells $N$',
       ylabel='Mean absolute normal-flux error (code-light units)',
       title='Initial-state local oracle; exact cell averages')
ax.set_xticks([32,64,128],[32,64,128])
ax.minorticks_off()
ax.grid(True,which='both',alpha=.2)
ax.legend(fontsize=7,ncol=2)
fig.tight_layout()
fig.savefig(out/'figure_highR_face_oracle_20261212.pdf',bbox_inches='tight')
fig.savefig(out/'figure_highR_face_oracle_20261212.png',dpi=180,bbox_inches='tight')
plt.close(fig)
print('saved figures and profile CSV')
