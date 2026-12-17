#!/usr/bin/env python3
"""Locate the reproducible late instability near the translated SMR cube corner."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_shifted import POSITIONS, reference

MODES=('original','tangent_off','guarded')
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
    'font.size':9,'axes.labelsize':10,'legend.fontsize':8,'lines.linewidth':1.4,
    'axes.linewidth':.8,'pdf.fonttype':42})


def snapshot(path:Path):
    with h5py.File(path) as h:
        data=np.asarray(h['user_out_var'][0,:])
        imin=np.unravel_index(np.argmin(data),data.shape)
        imax=np.unravel_index(np.argmax(data),data.shape)
        def coord(index):
            b,k,j,i=index
            return tuple(float(h[f'x{axis}v'][b,idx]) for axis,idx in
                         ((1,i),(2,j),(3,k)))
        return {'time':float(h.attrs['Time']),'minimum':float(data[imin]),
                'maximum':float(data[imax]),'min_xyz':coord(imin),'max_xyz':coord(imax)}


def load_fine(path:Path, component:int=0):
    fine=np.full((128,128,128),np.nan)
    with h5py.File(path) as h:
        for b,level in enumerate(h['Levels'][:]):
            if level!=1:continue
            array=np.asarray(h['user_out_var'][component,b])
            start=[round(128*float(h[f'x{axis}f'][b,0])) for axis in (3,2,1)]
            slices=tuple(slice(s,s+count) for s,count in zip(start,array.shape))
            fine[slices]=array
    return fine


def save(fig,out,name):
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight',pad_inches=.12)
    fig.savefig(out/f'{name}.png',dpi=210,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    dirs={m:args.root/'moved_diagnostic_runs'/f'diagonal_s64_moved_{m}' for m in MODES}
    rows=[]
    for mode,folder in dirs.items():
        paths=sorted(folder.glob('*.fields.*.athdf'))
        rho_initial=load_fine(paths[0],1)
        for path in paths:
            data=snapshot(path)
            rho=load_fine(path,1)
            data['rho_max_change']=float(np.nanmax(np.abs(rho-rho_initial)))
            data['rho_min']=float(np.nanmin(rho))
            rows.append(dict(mode=mode,**data))
    with (args.out/'instability_snapshots.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(9.8,3.4),layout='constrained')
    for mode,folder in dirs.items():
        hst=next(folder.glob('*.hst'))
        arr=np.loadtxt(hst)
        axes[0].plot(arr[:,0],arr[:,10],label=mode)
        points=[r for r in rows if r['mode']==mode]
        axes[1].plot([r['time'] for r in points],[r['minimum'] for r in points],
                     marker='o',ms=3,label=mode)
    axes[0].set(xlabel='Time',ylabel='Active-cell maximum Er',ylim=(1.0,None))
    axes[1].set(xlabel='Time',ylabel='Active-cell minimum Er',ylim=(.7,1.01))
    for ax in axes:ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    save(fig,args.out,'instability_time_history')

    fig,axes=plt.subplots(1,2,figsize=(9.5,3.3),layout='constrained')
    for mode in MODES:
        s=[r for r in rows if r['mode']==mode]
        axes[0].plot([r['time'] for r in s],
                     [max(r['rho_max_change'],1e-17) for r in s],
                     marker='o',ms=2.5,label=mode)
        axes[1].plot([r['time'] for r in s],
                     [max(1-r['minimum'],1e-17) for r in s],
                     marker='o',ms=2.5,label=mode)
    axes[0].set(xlabel='Time',ylabel='Maximum change in gas density',yscale='log')
    axes[1].set(xlabel='Time',ylabel='1 − minimum radiation energy',yscale='log')
    for ax in axes:ax.grid(alpha=.2,which='both')
    axes[0].legend(frameon=False)
    save(fig,args.out,'density_precedes_radiation')

    ref=reference(64,128,POSITIONS['diagonal'])
    zidx=21  # z=0.16796875: location of the minimum at t=0.016.
    xlo,xhi=16,48; ylo,yhi=48,80
    fields=[]
    for mode,folder in dirs.items():
        path=sorted(folder.glob('*.fields.*.athdf'))[-1]
        fields.append(load_fine(path)[zidx,ylo:yhi,xlo:xhi]-ref[zidx,ylo:yhi,xlo:xhi])
    scale=max(np.nanmax(np.abs(f)) for f in fields)
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.2),layout='constrained')
    for ax,mode,field in zip(axes,MODES,fields):
        im=ax.imshow(field,origin='lower',extent=(xlo/128,xhi/128,ylo/128,yhi/128),
                     cmap='coolwarm',vmin=-scale,vmax=scale,interpolation='nearest')
        ax.plot(.125,.375,'ko',ms=3,label='SMR corner')
        ax.set(title=mode,xlabel='x',ylabel='y',aspect='equal')
    fig.colorbar(im,ax=axes,label='Er − analytic BE cell average',shrink=.77)
    save(fig,args.out,'instability_corner_error')
    err=load_fine(sorted(dirs['original'].glob('*.fields.*.athdf'))[-1])-ref
    planes=((err[21,48:80,16:48],(16/128,48/128,48/128,80/128),'x','y','z=0.168'),
            (err[16:48,53,16:48],(16/128,48/128,16/128,48/128),'x','z','y=0.418'),
            (err[16:48,48:80,18],(48/128,80/128,16/128,48/128),'y','z','x=0.145'))
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.2),layout='constrained')
    scale=max(np.nanmax(np.abs(p[0])) for p in planes)
    for ax,(field,extent,xlab,ylab,title) in zip(axes,planes):
        im=ax.imshow(field,origin='lower',extent=extent,cmap='coolwarm',
                     vmin=-scale,vmax=scale,interpolation='nearest')
        ax.set(title=title,xlabel=xlab,ylabel=ylab,aspect='equal')
    fig.colorbar(im,ax=axes,label='Er − analytic BE cell average',shrink=.77)
    save(fig,args.out,'instability_corner_three_planes')
    folder=dirs['original'];paths=sorted(folder.glob('*.fields.*.athdf'))
    rho_change=load_fine(paths[-1],1)-load_fine(paths[0],1)
    planes=((rho_change[21,48:80,16:48],(16/128,48/128,48/128,80/128),'x','y','z=0.168'),
            (rho_change[16:48,53,16:48],(16/128,48/128,16/128,48/128),'x','z','y=0.418'),
            (rho_change[16:48,48:80,18],(48/128,80/128,16/128,48/128),'y','z','x=0.145'))
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.2),layout='constrained')
    scale=max(np.nanmax(np.abs(p[0])) for p in planes)
    for ax,(field,extent,xlab,ylab,title) in zip(axes,planes):
        im=ax.imshow(field,origin='lower',extent=extent,cmap='coolwarm',
                     vmin=-scale,vmax=scale,interpolation='nearest')
        ax.set(title=title,xlabel=xlab,ylabel=ylab,aspect='equal')
    fig.colorbar(im,ax=axes,label='Gas density − initial gas density',shrink=.77)
    save(fig,args.out,'density_corner_three_planes')
    print('snapshot_rows',len(rows),'min_final',[(r['mode'],r['minimum'],r['min_xyz'])
        for r in rows if abs(r['time']-.016)<1e-12])


if __name__=='__main__':main()
