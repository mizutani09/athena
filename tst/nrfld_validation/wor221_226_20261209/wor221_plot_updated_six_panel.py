#!/usr/bin/env python3
"""Six-panel Figure-10 candidate including same-operator diagnostic MG cycles."""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from wor221_analyze_full_history import analytic, final_profile, weighted_relative


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--history-root',type=Path,required=True)
    ap.add_argument('--mg-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader((args.output/'convergence_history.csv').open()))
    mg_norm={}
    for line in csv.DictReader((args.output/'mg_fixed_schur_history.csv').open()):
        if line['method']=='diagnostic MG Richardson':
            mg_norm[(line['layout'],int(line['n']),int(line['iteration']))]=line
    extra=[]
    for folder in sorted(args.mg_root.glob('gaussian_*_n*')):
        match=re.fullmatch(r'gaussian_(uniform|amr)_n(\d+)',folder.name)
        if not match: continue
        layout,n=match.group(1),int(match.group(2))
        ref,dt,_=final_profile(args.history_root/folder.name/'reference')
        files=sorted((folder/'diagnostic/history').glob('mg_rank*.csv'))
        if not files: raise RuntimeError(f'missing MG history: {folder}')
        pieces={}
        for file in files:
            arr=np.loadtxt(file,delimiter=',',ndmin=2)
            for iteration in np.unique(arr[:,1].astype(int)):
                pieces.setdefault(int(iteration),[]).append(arr[arr[:,1]==iteration])
        for iteration,parts in sorted(pieces.items()):
            data=np.concatenate(parts)
            physical=data[:,10]+data[:,11]
            v=data[:,9]; width=np.cbrt(v)
            be=analytic(data[:,6],width,dt,'be')
            discrete=np.array([ref[round(x,13)] for x in data[:,6]])
            denom=be-1.
            key=(layout,n,iteration)
            if key not in mg_norm: raise RuntimeError(f'missing norm {key}')
            extra.append(dict(layout=layout,finest_n=n,method='diagnostic_mg',
                              iteration=iteration,
                              error_analytic_be=weighted_relative(physical,be,v,denom),
                              error_discrete=weighted_relative(physical,discrete,v,denom),
                              true_residual_volume=float(mg_norm[key]['true_residual_volume'])))
    if len(extra)<6: raise RuntimeError('incomplete MG matrix')
    with (args.output/'mg_analytic_history.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(extra[0]),lineterminator='\n')
        w.writeheader();w.writerows(extra)
    all_rows=rows+extra
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,
                         'pdf.fonttype':42,'axes.linewidth':0.8,
                         'lines.linewidth':1.25})
    colors={64:'#1b9e77',128:'#d95f02',256:'#7570b3'}
    styles={'none':'-','mg':'--','diagnostic_mg':':'}
    names={'none':'no PC','mg':'FGMRES+MG','diagnostic_mg':'fixed-Schur MG'}
    fig,axes=plt.subplots(2,3,figsize=(10.4,6.55),sharex='row',layout='constrained')
    for row,layout in enumerate(['uniform','amr']):
        for n in [64,128,256]:
            for method in ['none','mg','diagnostic_mg']:
                group=[r for r in all_rows if r['layout']==layout and
                       int(r['finest_n'])==n and r['method']==method]
                group.sort(key=lambda r:int(r['iteration']))
                for col,key in enumerate(['error_analytic_be','error_discrete','true_residual_volume']):
                    axes[row,col].semilogy([int(r['iteration']) for r in group],
                        [max(float(r[key]),1e-16) for r in group],
                        color=colors[n],linestyle=styles[method],
                        label=f'Nx={n}, {names[method]}')
    for col,title in enumerate(['Error to analytic BE field',
                                'Error to discrete field','True relative residual']):
        axes[0,col].set_title(title)
    for row,name in enumerate(['Uniform','Fixed AMR']):
        axes[row,0].set_ylabel(f'{name}: relative L2')
    for ax in axes[1]: ax.set_xlabel('FGMRES iterations / diagnostic MG cycles')
    for ax in axes.flat:ax.grid(which='both',alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=7.7,frameon=False)
    for ext in ['pdf','png']:
        fig.savefig(args.output/f'wor221_convergence_six_panel_with_diagnostic_mg.{ext}',dpi=180)
    print('MG points',len(extra))


if __name__=='__main__':main()
