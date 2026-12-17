#!/usr/bin/env python3
"""Compare static-medium 3-D Gaussian SMR and uniform controls at t=0.03."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_shifted import POSITIONS,analyse_snapshot,reference


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    refs={n:reference(120,n,POSITIONS['diagonal']) for n in (64,128)}
    rows=[]
    runs=(list((args.root/'fixed_hydro_comparison_runs').glob('s64_r*'))
          +list((args.root/'fixed_hydro_timed_uniform_runs').glob('u*_r*'))
          +list((args.root/'fixed_central_runs').glob('s64_r*'))
          +list((args.root/'face_loop_fixed_runs').glob('*_r*')))
    for run in sorted(runs):
        match=re.fullmatch(r'(s64|u64|u128|center|moved)_r([123])',run.name)
        if not match:continue
        grid,repeat=match.groups()
        if run.parent.name=='fixed_central_runs':grid='s64_center'
        elif run.parent.name=='face_loop_fixed_runs':grid='opt_'+grid
        status=(run/'status.txt').read_text().strip() if (run/'status.txt').exists() else 'missing'
        timers=[json.loads(path.read_text()) for path in run.glob('performance_rank*.json')]
        row=dict(grid=grid,repeat=int(repeat),status=status,rank_count=len(timers))
        if status!='returncode=0' or len(timers)!=64:
            row['error']='invalid_status_or_timers';rows.append(row);continue
        steps=min(len(t['steps']) for t in timers)
        row['measured_steps']=steps
        row['wall_s_per_measured_step']=max(t['wall_seconds']-t['seconds']['output']
                                            for t in timers)/steps
        row['fld_solve_s_per_measured_step']=max(t['seconds']['fld_solve']
                                                 for t in timers)/steps
        row['newton_per_measured_step']=median(sum(s['newton_iterations']
                for s in t['steps'])/len(t['steps']) for t in timers)
        fg=re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)',
                      (run/'mpi-0.log').read_text())
        row['fgmres_per_step']=sum(int(k) for k,_ in fg)/120
        row['max_linear_residual']=max(float(v) for _,v in fg)
        snaps=sorted(run.glob('*.fields.*.athdf'))
        if len(snaps)!=2:
            row['error']='missing_final_snapshot';rows.append(row);continue
        initial=analyse_snapshot(snaps[0],refs)
        final=analyse_snapshot(snaps[-1],refs)
        row.update(L1=final['L1'],L2=final['L2'],Linf=final['Linf'],
                   active_cells=final['active_cells'],min_Er=final['min_Er'],
                   rho_Linf=final['rho_Linf'],final_time=final['time'],
                   energy_drift=(final['energy']-initial['energy'])/initial['energy'])
        valid=(steps==115 and len(fg)>=120 and row['max_linear_residual']<1e-10
               and abs(row['final_time']-.03)<1e-12 and row['min_Er']>0
               and row['rho_Linf']<1e-12 and abs(row['energy_drift'])<1e-12)
        row['error']='' if valid else 'numerical_check_failed'
        rows.append(row)
    if not rows:raise RuntimeError('no runs')
    with (args.out/'fixed_hydro_metrics.csv').open('w',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
       'font.size':9,'axes.labelsize':10,'legend.fontsize':8,'lines.linewidth':1.3,
       'axes.linewidth':.8,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.5,4),layout='constrained')
    colors={'u64':'#315f8f','u128':'#698daf','s64':'#33826b'}
    for grid in ('u64','s64','u128'):
        z=[r for r in rows if r['grid']==grid and not r.get('error')]
        if not z:continue
        x=[r['wall_s_per_measured_step'] for r in z]
        y=[r['L1'] for r in z]
        ax.scatter(x,y,s=30,color=colors[grid],label=f'{grid.upper()}: {z[0]["active_cells"]:,} cells')
        ax.scatter([median(x)],[median(y)],s=105,facecolors='none',
                   edgecolors=colors[grid],linewidths=1.2)
    ax.set(xlabel='Measured wall seconds / step (output excluded)',
           ylabel='Volume-weighted L1 error at t=0.03',yscale='log')
    ax.grid(alpha=.2,which='both');ax.legend(frameon=False)
    fig.savefig(args.out/'fixed_hydro_error_cost.pdf',bbox_inches='tight',pad_inches=.12)
    fig.savefig(args.out/'fixed_hydro_error_cost.png',dpi=210,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.2,4.2),layout='constrained')
    extra=(('u64','U64 original','#315f8f','o'),
           ('u128','U128 original','#698daf','o'),
           ('s64_center','SMR central original','#bd6b24','s'),
           ('s64','SMR moved original','#33826b','s'),
           ('opt_u128','U128 face-only','#8eb2cd','^'),
           ('opt_center','SMR central face-only','#df9d5b','^'),
           ('opt_moved','SMR moved face-only','#71a995','^'))
    for grid,label,color,marker in extra:
        z=[r for r in rows if r['grid']==grid and not r.get('error')]
        if not z:continue
        x=[r['wall_s_per_measured_step'] for r in z]
        y=[r['L1'] for r in z]
        ax.scatter(x,y,s=30,color=color,marker=marker,label=label)
        ax.scatter([median(x)],[median(y)],s=115,facecolors='none',
                   edgecolors=color,marker=marker,linewidths=1.2)
    ax.set(xlabel='Measured wall seconds / step (output excluded)',
           ylabel='Volume-weighted L1 error at t=0.03',yscale='log')
    ax.grid(alpha=.2,which='both');ax.legend(frameon=False,fontsize=7,ncol=2)
    fig.savefig(args.out/'fixed_patch_tradeoff.pdf',bbox_inches='tight',pad_inches=.12)
    fig.savefig(args.out/'fixed_patch_tradeoff.png',dpi=210,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
    print('total',len(rows),'valid',sum(not r.get('error') for r in rows))


if __name__=='__main__':main()
