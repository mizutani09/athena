#!/usr/bin/env python3
"""Paper-style figures for three-component fixed-SMR Fourier diffusion."""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from summarize_volume import role,read
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from plot_rotation import map_from_hdf,symmetry


def style():
    plt.rcParams.update({'font.family':'serif','font.size':10,'axes.labelsize':10,
        'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,
        'legend.fontsize':8,'lines.linewidth':1.35,'axes.linewidth':.9,
        'pdf.fonttype':42,'savefig.dpi':220})


def save(fig,path):
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'),bbox_inches='tight',dpi=220)
    plt.close(fig)


def mode(row):
    return tuple(int(row[f'mode_n{i}']) for i in (1,2,3))


def box(row):
    return tuple(float(row[f'length{i}']) for i in (1,2,3))


def direction_label(mode_,box_):
    k=tuple(m/l for m,l in zip(mode_,box_))
    return '('+','.join(f'{v:+.2f}' for v in k)+')'


def setup(out):
    x=np.linspace(0,1,256)
    y=np.linspace(0,1.75,320)
    z=np.linspace(0,1.75,320)
    xx,yy=np.meshgrid(x,y)
    yz,zz=np.meshgrid(y,z)
    e_xy=1+.05*np.cos(2*np.pi*(xx+yy/1.75))
    e_yz=1+.05*np.cos(2*np.pi*(.5+yz/1.75+zz/1.75))
    fig,axs=plt.subplots(1,2,figsize=(6.7,3.1),constrained_layout=True)
    im=axs[0].imshow(e_xy,origin='lower',extent=(0,1,0,1.75),aspect='auto',
                     cmap='viridis',vmin=.95,vmax=1.05)
    for location in (.25,.75):
        axs[0].axvline(location,c='white',ls='--',lw=1.2)
    axs[0].set(xlabel='x',ylabel='y',title='x–y slice at z=0')
    axs[1].imshow(e_yz,origin='lower',extent=(0,1.75,0,1.75),aspect='auto',
                  cmap='viridis',vmin=.95,vmax=1.05)
    axs[1].set(xlabel='y',ylabel='z',title='y–z slice at x=0.5 (fine slab)')
    fig.colorbar(im,ax=axs,shrink=.85,label=r'Initial $E_r$')
    fig.suptitle(r'$E_r=1+0.05\cos[2\pi(x+y/1.75+z/1.75)]$; dashed: fixed SMR faces')
    save(fig,out/'volume_setup')


def spatial_maps(rows,out):
    """Two independent slices of the same 3-D cell-average error field."""
    chosen=None
    for n in (64,32):
        target=[r for r in rows if int(r['root_n'])==n
                and mode(r)==(1,1,1) and box(r)==(1.,1.75,1.75)
                and (r['kind']=='uniform' or int(r['slab_normal'])==1)]
        by={r['kind']:r for r in target}
        if all(k in by for k in ('uniform','smr_on','smr_off')):
            chosen=(n,by);break
    if chosen is None:return
    n,by=chosen
    errors={kind:map_from_hdf(by[kind],True) for kind in ('uniform','smr_on','smr_off')}
    final=map_from_hdf(by['smr_on'],False)
    slices=(('x–y: first z layer',lambda a:a[:,:,0].T,(0,1,0,1.75),'x','y'),
            ('y–z: near x=0.5',lambda a:a[a.shape[0]//2,:,:].T,(0,1.75,0,1.75),'y','z'))
    maxerr=max(float(np.max(abs(v))) for v in errors.values())
    floor=maxerr*1e-6
    norm=LogNorm(vmin=floor,vmax=maxerr)
    fig,axs=plt.subplots(2,4,figsize=(10.8,5.8),constrained_layout=True)
    positive=negative=None
    for i,(slice_name,extract,extent,xlabel,ylabel) in enumerate(slices):
        for j,(title,field) in enumerate((('final $E_r$',final),
                ('uniform error',errors['uniform']),('SMR on error',errors['smr_on']),
                ('SMR off error',errors['smr_off']))):
            ax=axs[i,j];data=extract(field)
            if j==0:
                ax.imshow(data,origin='lower',extent=extent,cmap='viridis',
                          vmin=.95,vmax=1.05,interpolation='nearest',aspect='auto')
            else:
                positive=ax.imshow(np.ma.masked_less_equal(data,floor),origin='lower',
                    extent=extent,cmap='Reds',norm=norm,interpolation='nearest',aspect='auto')
                negative=ax.imshow(np.ma.masked_less_equal(-data,floor),origin='lower',
                    extent=extent,cmap='Blues',norm=norm,interpolation='nearest',aspect='auto')
            if i==0:
                for face in (.25,.75):ax.axvline(face,c='k',ls='--',lw=.8,alpha=.7)
            ax.set_title(title);ax.set_xlabel(xlabel)
            if j==0:ax.set_ylabel(slice_name+'\n'+ylabel)
    fig.colorbar(axs[0,0].images[0],ax=axs[:,0],shrink=.65,label='$E_r$')
    fig.colorbar(positive,ax=axs[:,1:],shrink=.52,pad=.02,
                 label='Positive cell-average error (log)')
    fig.colorbar(negative,ax=axs[:,1:],shrink=.52,pad=.02,
                 label='Magnitude of negative error (log)')
    fig.suptitle(f'3-D Fourier mode; root N={n}, finest N={2*n}; analytic BE cell-average reference')
    save(fig,out/'volume_spatial_error')


def matrix(rows,out):
    full_ns=[n for n in (32,64,128) if sum(int(r['root_n'])==n for r in rows)==84]
    if not full_ns:return
    n=max(full_ns)
    subset=[r for r in rows if int(r['root_n'])==n]
    directions=sorted({(mode(r),box(r)) for r in subset})
    by={(mode(r),box(r),int(r['slab_normal']),r['kind']):r for r in subset}
    on=np.full((12,3),np.nan);ratio=on.copy()
    for i,key in enumerate(directions):
        for normal in (1,2,3):
            a=by[(*key,normal,'smr_on')]
            b=by[(*key,normal,'smr_off')]
            on[i,normal-1]=float(a['L1'])
            ratio[i,normal-1]=float(b['L1'])/float(a['L1'])
    fig,axs=plt.subplots(1,2,figsize=(8.7,6.0),constrained_layout=True)
    for ax,value,cmap,title in zip(axs,(np.log10(on),np.log10(ratio)),
           ('viridis','coolwarm'),(r'SMR on: $\log_{10} L_1$',
           r'$\log_{10}(L_{1,\rm off}/L_{1,\rm on})$')):
        im=ax.imshow(value,cmap=cmap,aspect='auto',interpolation='nearest')
        ax.set_title(title)
        ax.set_xticks(range(3),('x','y','z'))
        ax.set_xlabel('SMR slab normal')
        ax.set_yticks(range(12),[direction_label(*v) for v in directions],fontsize=7)
        for i in range(12):
            for j in range(3):
                ink=('black' if value[i,j]>-5.65 else 'white') if cmap=='viridis' else 'black'
                ax.text(j,i,f'{value[i,j]:.2f}',ha='center',va='center',fontsize=7,color=ink)
        fig.colorbar(im,ax=ax,shrink=.86,pad=.02)
    fig.suptitle(f'Three-component Fourier mode; root N={n}; finest N={2*n}')
    save(fig,out/'volume_orientation_matrix')


def convergence(rows,out):
    roles=('primary_normal','transverse_normal')
    colors={'uniform':'#243f6b','smr_on':'#b24435','smr_off':'#788338'}
    markers={'uniform':'o','smr_on':'s','smr_off':'^'}
    fig,axs=plt.subplots(1,2,figsize=(8.0,3.5),constrained_layout=True)
    for ax,slab_role in zip(axs,roles):
        guide_start=[float(r['L1']) for r in rows if int(r['root_n'])==32
                     and r['kind']=='smr_on' and role(r)==slab_role]
        if guide_start:
            baseline=.65*sum(guide_start)/len(guide_start)
            guide_x=np.array([64.,128.])
            ax.loglog(guide_x,baseline*(guide_x/64.)**-2,'k:',lw=1.0,
                      label=r'$p=2$ guide')
        for kind in ('uniform','smr_on','smr_off'):
            series=[]
            for n in (32,64,128):
                items=[float(r['L1']) for r in rows if int(r['root_n'])==n
                       and r['kind']==kind and (kind=='uniform' or role(r)==slab_role)]
                if items:series.append((2*n,sum(items)/len(items),len(items)))
            if series:
                x,y,_=zip(*series)
                ax.loglog(x,y,color=colors[kind],marker=markers[kind],label=kind)
                if len(x)>1:
                    orders=[math.log(y[i]/y[i+1],2) for i in range(len(x)-1)]
                    ax.text(.03,.03+.11*('uniform','smr_on','smr_off').index(kind),
                            f'{kind}: p='+','.join(f'{v:.2f}' for v in orders),
                            color=colors[kind],transform=ax.transAxes,fontsize=7)
        ax.set_title('Slab normal: '+('primary wave axis' if slab_role=='primary_normal'
                                   else 'transverse wave axis'))
        ax.set_xlabel('Finest cells per unit length')
        ax.set_ylabel(r'Volume-weighted absolute $L_1$')
        ax.grid(True,which='both',alpha=.22)
    axs[0].legend(frameon=False)
    fig.suptitle('Analytic backward-Euler cell-average reference')
    save(fig,out/'volume_spatial_convergence')


def planar_comparison(rows,planar,out):
    if not planar:return
    colors={'planar':'#245782','3D':'#b24435'}
    fig,axs=plt.subplots(1,2,figsize=(7.8,3.4),constrained_layout=True)
    for ax,slab_role in zip(axs,('primary_normal','transverse_normal')):
        for dataset,name in ((planar,'planar'),(rows,'3D')):
            for kind,ls in (('smr_on','-'),('smr_off','--')):
                series=[]
                for n in (32,64,128):
                    values=[]
                    for r in dataset:
                        if int(r['root_n'])!=n or r['kind']!=kind:continue
                        if name=='3D':matched=role(r)==slab_role
                        else:
                            m=mode(r);l=box(r);normal=int(r['slab_normal'])-1
                            matched=(sum(v!=0 for v in m)==2 and m[normal]!=0
                                     and ((l[normal]==1.)==(slab_role=='primary_normal')))
                        if matched:values.append(float(r['L1']))
                    if values:series.append((2*n,sum(values)/len(values)))
                if series:
                    x,y=zip(*series)
                    ax.loglog(x,y,marker='o' if kind=='smr_on' else '^',ls=ls,
                              color=colors[name],label=f'{name} {kind}')
        ax.set_title('Slab normal: '+('primary' if slab_role=='primary_normal' else 'transverse'))
        ax.set_xlabel('Finest cells per unit length')
        ax.set_ylabel(r'Volume-weighted absolute $L_1$')
        ax.grid(True,which='both',alpha=.22)
    axs[1].legend(frameon=False,fontsize=7)
    fig.suptitle('Different physical |k|: compare trends, not equal error magnitudes')
    save(fig,out/'volume_vs_planar')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--orbits',type=Path)
    p.add_argument('--planar-summary',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);style()
    rows=read(a.summary)
    planar=read(a.planar_summary) if a.planar_summary else []
    setup(a.out);spatial_maps(rows,a.out);matrix(rows,a.out);convergence(rows,a.out)
    planar_comparison(rows,planar,a.out)
    if a.orbits and a.orbits.exists():symmetry(read(a.orbits),a.out)


if __name__=='__main__':main()
