#!/usr/bin/env python3
"""Plot the one completed N=128 case separately from the full N=32/64 matrix."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter,FixedLocator,NullLocator
import numpy as np
from plot_volume import read,save,style,mode,box


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--representative-summary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);style()
    all_rows=read(a.summary);rep=read(a.representative_summary)
    if len(rep)!=1:raise ValueError('expected exactly one N=128 representative')
    high=rep[0]
    if int(high['root_n'])!=128 or high['kind']!='smr_on':raise ValueError('wrong representative')
    matched=[];uniform=[]
    for n in (32,64):
        candidates=[r for r in all_rows if int(r['root_n'])==n and mode(r)==mode(high)
                    and box(r)==box(high) and r['kind']=='smr_on'
                    and r['slab_normal']==high['slab_normal']]
        controls=[r for r in all_rows if int(r['root_n'])==n and mode(r)==mode(high)
                  and box(r)==box(high) and r['kind']=='uniform']
        if len(candidates)!=1 or len(controls)!=1:raise ValueError(f'missing N={n} match')
        matched.append(candidates[0]);uniform.append(controls[0])
    xs=np.array([64.,128.,256.])
    ys=np.array([float(r['L1']) for r in (*matched,high)])
    control=np.array([float(r['L1']) for r in uniform])
    orders=[math.log2(ys[i]/ys[i+1]) for i in (0,1)]
    fig,ax=plt.subplots(figsize=(5.6,3.7),constrained_layout=True)
    ax.loglog(xs,ys,color='#b24435',lw=1.5)
    ax.scatter(xs[:2],ys[:2],marker='s',s=45,color='#b24435',zorder=3,
               label='SMR on; block side 8')
    ax.scatter(xs[2],ys[2],marker='s',s=60,facecolor='white',
               edgecolor='#b24435',lw=1.5,zorder=4,label='SMR on; block side 16')
    ax.loglog(xs[:2],control,color='#243f6b',marker='o',lw=1.3,
              label='uniform; block side 8')
    guide=ys[1]*.7*(xs/xs[1])**-2
    ax.loglog(xs,guide,'k:',lw=1.0,label=r'$p=2$ guide')
    ax.text(np.sqrt(xs[0]*xs[1]),np.sqrt(ys[0]*ys[1])*1.25,
            rf'$p_{{32\rightarrow64}}={orders[0]:.3f}$',ha='center',fontsize=9,color='#b24435')
    ax.text(np.sqrt(xs[1]*xs[2]),np.sqrt(ys[1]*ys[2])*1.3,
            rf'$p_{{64\rightarrow128}}={orders[1]:.3f}$',ha='center',fontsize=9,color='#b24435')
    ax.xaxis.set_major_locator(FixedLocator(xs))
    ax.xaxis.set_major_formatter(FixedFormatter([str(int(x)) for x in xs]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(57,280)
    ax.set_xlabel('Finest cells per unit length')
    ax.set_ylabel(r'Volume-weighted absolute $L_1$')
    ax.set_title('Representative 3-D mode $n=(1,1,1)$; slab normal $x$')
    ax.grid(True,which='both',alpha=.22)
    ax.legend(frameon=False,fontsize=7,loc='upper right')
    save(fig,a.out/'volume_representative_n128')
    print('L1',ys.tolist(),'orders',orders,'block sides',[r['meshblock_size'] for r in (*matched,high)])


if __name__=='__main__':main()
