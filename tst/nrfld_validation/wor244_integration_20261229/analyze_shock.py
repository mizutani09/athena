#!/usr/bin/env python3
"""Compare the four finite-B HLLD shock profiles at the opacity jump."""
import csv
from pathlib import Path
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent


def profile(tag):
    path=sorted((HERE/'raw'/tag).glob('*.prim_x_slice.*.athdf'))[-1]
    with h5py.File(path) as f:
        x=np.concatenate([z[2:-2] for z in f['x1v'][:]])
        q=np.concatenate([f['prim'][:,b,0,0,2:-2]
                          for b in range(len(f['x1v']))],axis=1)
    order=np.argsort(x)
    return x[order],q[:,order]


def main():
    rows=[]
    fig,axs=plt.subplots(2,2,figsize=(9.2,6.4))
    for col,jump in enumerate([1.0,.1]):
        ax=axs[0,col]
        q=[]
        for case in range(4):
            tag=f'mhd_B0.15_jump{jump:g}_case{case}'
            x,field=profile(tag)
            q.append(field)
            ax.plot(x,field[5],'-',lw=1.3,label=f'case {case}')
        for a,b in [(0,1),(0,2),(1,3),(2,3)]:
            for idx,name in [(0,'rho'),(1,'pressure'),(5,'Er')]:
                delta=q[b][idx]-q[a][idx]
                rows.append(dict(opacity_jump=jump,pair=f'{a}_to_{b}',
                                 field=name,l1=float(np.mean(abs(delta))),
                                 linf=float(np.max(abs(delta)))))
        ax.axvline(.5078125,color='black',ls=':',lw=.8)
        ax.set(title=f'opacity factor {jump:g}',xlabel='$x_1$',
               ylabel='$E_r$ (code units)',xlim=(.25,.75))
        ax.grid(alpha=.2)
        ax=axs[1,col]
        for case in (1,2,3):
            ax.plot(x,q[case][5]-q[0][5],'-o',ms=2,
                    lw=1.1,label=f'{case} − 0')
        ax.axvline(.5078125,color='black',ls=':',lw=.8)
        ax.set(xlabel='$x_1$',ylabel='$E_r - E_r^{(0)}$',xlim=(.35,.65))
        ax.grid(alpha=.2)
    axs[0,0].legend(frameon=False,fontsize=8)
    axs[1,0].legend(frameon=False,fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE/'hlld_opacity_jump_profiles.pdf')
    fig.savefig(HERE/'hlld_opacity_jump_profiles.png',dpi=190)
    with (HERE/'shock_comparison.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
