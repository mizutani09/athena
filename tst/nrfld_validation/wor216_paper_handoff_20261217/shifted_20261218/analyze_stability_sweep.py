#!/usr/bin/env python3
"""Summarize fixed-SMR long runs, including reproducible numerical failures."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    folders=('moved_diagnostic_runs','stability_runs','placement_stability_runs',
             'coefficient_runs','face_loop_moved_runs','uniform_stability_runs',
             'coarse_stability_runs','fixed_hydro_runs',
             'zero_radiation_pulse_diag_runs','rk3_hydro_runs')
    rows=[];series=[]
    for parent in folders:
        for run in sorted((args.root/parent).glob('*')):
            if not run.is_dir():continue
            status=(run/'status.txt').read_text().strip() if (run/'status.txt').exists() else 'missing'
            log=(run/'mpi-0.log').read_text(errors='replace') if (run/'mpi-0.log').exists() else ''
            matches=list(re.finditer(r'cycle=(\d+) time=([0-9.eE+-]+)',log))
            cycle=int(matches[-1].group(1)) if matches else -1
            time=float(matches[-1].group(2)) if matches else float('nan')
            snaps=[]
            for path in sorted(run.glob('*.fields.*.athdf')):
                with h5py.File(path) as h:
                    a=np.asarray(h['user_out_var'][0,:])
                    snaps.append((float(h.attrs['Time']),float(a.min()),float(a.max())))
            if snaps:
                for t,minimum,maximum in snaps:
                    series.append(dict(group=parent,run=run.name,time=t,minimum=minimum,
                                       maximum=maximum))
            rows.append(dict(group=parent,run=run.name,status=status,last_cycle=cycle,
                             last_log_time=time,last_snapshot_time=snaps[-1][0] if snaps else '',
                             last_snapshot_min_Er=snaps[-1][1] if snaps else '',
                             last_snapshot_max_Er=snaps[-1][2] if snaps else '',
                             numerical_failure='FATAL ERROR in FLD radiation energy' in
                               (run/'run.log').read_text(errors='replace') if (run/'run.log').exists() else False))
    def write(name,data):
        if not data:return
        with (args.out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write('stability_summary.csv',rows);write('stability_snapshots.csv',series)
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
                         'font.size':9,'axes.labelsize':10,'legend.fontsize':8,
                         'lines.linewidth':1.4,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(10.3,3.5),layout='constrained')
    show=(('moved_diagnostic_runs','diagonal_s64_moved_original'),
          ('stability_runs','halfdt'),('stability_runs','flatD'),
          ('coefficient_runs','flatD_corner'),('coefficient_runs','flatD_max'),
          ('coefficient_runs','grad025'))
    for group,run in show:
        s=[r for r in series if r['group']==group and r['run']==run]
        if not s:continue
        label=run.replace('diagonal_s64_moved_','')
        for ax,y in ((axes[0],[r['minimum'] for r in s]),
                     (axes[1],[max(1-r['minimum'],1e-16) for r in s])):
            ax.plot([r['time'] for r in s],y,marker='o',ms=2.5,label=label)
    axes[0].set(xlabel='Physical time',ylabel='Minimum active-cell Er',ylim=(0.75,1.01))
    axes[1].set(xlabel='Physical time',ylabel='1 − minimum active-cell Er',
                yscale='log',ylim=(1e-16,1))
    for ax in axes:ax.grid(alpha=.25,which='both')
    axes[0].legend(frameon=False,ncol=2,fontsize=7)
    fig.savefig(args.out/'stability_variants.pdf',bbox_inches='tight',pad_inches=.12)
    fig.savefig(args.out/'stability_variants.png',dpi=210,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
    print('runs',len(rows),'numerical_failures',sum(r['numerical_failure'] for r in rows))


if __name__=='__main__':main()
