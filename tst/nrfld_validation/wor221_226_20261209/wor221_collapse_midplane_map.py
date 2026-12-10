#!/usr/bin/env python3
"""Map signed and absolute first-Schur correction error near the second core."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    return np.loadtxt(path,delimiter=',',ndmin=2)


def key(a):
    return a[:,2].astype(np.int64)*512+a[:,3].astype(np.int64)*64+a[:,4].astype(np.int64)*8+a[:,5].astype(np.int64)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,default=Path('/work/mizutaniks/wor221_124_collab_20261210'))
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    runs={'no_pc':args.work/'collapse_no_pc_361463/history',
          'fgmres_mg':args.work/'collapse_fgmres_mg_361461/history',
          'fixed_mg':args.work/'collapse_fixed_mg_361462/history',
          'strict_ref':args.work/'collapse_strict_ref_361464/history'}
    targets=[('no_pc',1),('no_pc',20),('no_pc',88),('fgmres_mg',1),('fixed_mg',1)]
    gathered={item:[] for item in targets}
    for rank in range(128):
        ref=rows(runs['strict_ref']/f'full_rank{rank}.csv')
        ref=ref[ref[:,1]==np.max(ref[:,1])]
        rk=key(ref);order=np.argsort(rk);rk=rk[order];ref=ref[order]
        for method in ['no_pc','fgmres_mg','fixed_mg']:
            name='mg' if method=='fixed_mg' else 'full'
            a=rows(runs[method]/f'{name}_rank{rank}.csv')
            for m,it in targets:
                if m!=method:continue
                sub=a[a[:,1]==it]
                if not len(sub):raise RuntimeError(f'missing {method} k={it} rank={rank}')
                pos=np.searchsorted(rk,key(sub))
                if np.any(pos>=len(ref)) or np.any(rk[pos]!=key(sub)):
                    raise RuntimeError('reference cell mismatch')
                dx=np.cbrt(sub[:,9]);mid=np.abs(sub[:,7])<=dx
                sub=sub[mid];ref_here=ref[pos[mid]]
                signed=(sub[:,10]+sub[:,11])-(ref_here[:,10]+ref_here[:,11])
                gathered[(m,it)].append(np.column_stack((sub[:,6],sub[:,7],sub[:,8],dx[mid],signed)))
    with (args.output/'collapse_midplane_errors.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['method','iteration','x','y','z','cell_width','signed_correction_error','absolute_correction_error'])
        for (method,it),parts in gathered.items():
            a=np.concatenate(parts)
            stride=max(1,len(a)//10000)
            for row in a[::stride]:
                w.writerow([method,it,*row,abs(row[-1])])
    fig,axes=plt.subplots(1,4,figsize=(13.2,3.4),layout='constrained')
    for ax,(method,it) in zip(axes,targets[:4]):
        a=np.concatenate(gathered[(method,it)])
        color=np.log10(np.maximum(np.abs(a[:,4]),1e-12))
        sc=ax.scatter(a[:,0],a[:,2],c=color,s=2,cmap='viridis',vmin=-12,vmax=9,
                      linewidths=0,rasterized=True)
        ax.set_xscale('symlog',linthresh=.01);ax.set_yscale('symlog',linthresh=.01)
        ax.set(xlabel='x [code length]',title=f'{method}, k={it}')
        ax.set_xticks([-1e3,-1,0,1,1e3],['-1000','-1','0','1','1000'])
        ax.set_yticks([-1e3,-1,0,1,1e3],['-1000','-1','0','1','1000'])
        ax.tick_params(labelsize=7)
        ax.set_aspect('equal',adjustable='box')
    axes[0].set_ylabel('z [code length]')
    fig.colorbar(sc,ax=axes,label=r'$\log_{10}|\delta E_k-\delta E_*|$ [code energy]')
    for ext in ['pdf','png']:
        fig.savefig(args.output/f'collapse_midplane_error_map.{ext}',dpi=180)
    print('central-plane cells:',{f'{m}_{i}':sum(map(len,p)) for (m,i),p in gathered.items()})


if __name__=='__main__':main()
