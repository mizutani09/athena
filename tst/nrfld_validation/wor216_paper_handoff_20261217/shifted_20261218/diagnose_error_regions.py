#!/usr/bin/env python3
"""Decompose shifted-Gaussian SMR error into coarse/fine and interface bands."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_shifted import POSITIONS, reference

CASES=('u32','u40','s32','u64','u80','s64','u128')
REGIONS=('coarse_far','coarse_band','fine_band','fine_far')

def analyze(path,refs,root_n,bounds=((.25,.75),(.25,.75),(.25,.75))):
    sums={k:0.0 for k in REGIONS}; mass={k:0.0 for k in REGIONS}
    l2={k:0.0 for k in REGIONS}; vols={k:0.0 for k in REGIONS}
    with h5py.File(path) as h:
        levels=h['Levels'][:]
        for b,level in enumerate(levels):
            field=np.asarray(h['user_out_var'][0,b])
            faces=[np.asarray(h[f'x{i}f'][b]) for i in (3,2,1)]
            n=round(1/float(faces[0][1]-faces[0][0]))
            start=[round(float(f[0])*n) for f in faces]
            sl=tuple(slice(s,s+count) for s,count in zip(start,field.shape))
            err=np.abs(field-refs[n][sl])
            z,y,x=[0.5*(f[:-1]+f[1:]) for f in faces]
            zz,yy,xx=np.meshgrid(z,y,x,indexing='ij')
            (xmin,xmax),(ymin,ymax),(zmin,zmax)=bounds
            inside=((xx>=xmin)&(xx<=xmax)&(yy>=ymin)&(yy<=ymax)&(zz>=zmin)&(zz<=zmax))
            inner=np.minimum.reduce((xx-xmin,xmax-xx,yy-ymin,ymax-yy,zz-zmin,zmax-zz))
            outer=np.sqrt(np.maximum(xmin-xx,0)**2+np.maximum(xx-xmax,0)**2+
                          np.maximum(ymin-yy,0)**2+np.maximum(yy-ymax,0)**2+
                          np.maximum(zmin-zz,0)**2+np.maximum(zz-zmax,0)**2)
            band=np.where(inside,inner,outer)<2/root_n
            vol=n**-3
            if np.max(levels)==0:
                # Uniform control: same geometric four regions, without a level change.
                names=np.where(inside,np.where(band,'fine_band','fine_far'),
                               np.where(band,'coarse_band','coarse_far'))
            else:
                names=np.where(level>0,np.where(band,'fine_band','fine_far'),
                               np.where(band,'coarse_band','coarse_far'))
            for k in REGIONS:
                mask=names==k
                sums[k]+=err[mask].sum()*vol
                l2[k]+=(err[mask]**2).sum()*vol
                mass[k]+=(field[mask]-1.0).sum()*vol
                vols[k]+=mask.sum()*vol
    total=sum(sums.values())
    return {'L1':total,**{f'L1_{k}':sums[k] for k in REGIONS},
            **{f'L1_share_{k}':sums[k]/total for k in REGIONS},
            **{f'L1_mean_{k}':sums[k]/vols[k] if vols[k] else 0 for k in REGIONS},
            **{f'contrast_mass_{k}':mass[k] for k in REGIONS},
            **{f'volume_{k}':vols[k] for k in REGIONS}}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for pos,center in POSITIONS.items():
        refs={n:reference(12,n,center) for n in (32,40,64,80,128)}
        for case in CASES:
            nroot=int(case[1:]);nroot=32 if case=='s32' else (64 if case=='s64' else nroot)
            path=next((a.root/'runs'/f'{pos}_{case}_r1').glob('*.fields.00001.athdf'))
            d=analyze(path,refs,nroot)
            rows.append({'position':pos,'case':case,**d})
            print(pos,case,'L1',d['L1'],'coarse share',d['L1_share_coarse_far']+d['L1_share_coarse_band'])
    with (a.out/'region_budget.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    colors=['#476f9d','#91b7d8','#d9a16c','#aa531a']
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout='constrained',sharey=True)
    for ax,case in zip(axes,('s32','s64')):
        xx=np.arange(len(POSITIONS));bottom=np.zeros(len(xx))
        for k,color in zip(REGIONS,colors):
            yy=np.array([next(r[f'L1_share_{k}'] for r in rows if r['position']==p and r['case']==case)
                         for p in POSITIONS])
            ax.bar(xx,yy,bottom=bottom,label=k.replace('_',' '),color=color,edgecolor='white')
            bottom+=yy
        ax.set(xticks=xx,xticklabels=list(POSITIONS),ylim=(0,1),title='SMR '+case[1:]+'/'+str(int(case[1:])*2),
               ylabel='Share of global volume-weighted L1 error')
        ax.tick_params(axis='x',rotation=25)
    axes[1].legend(loc='center left',bbox_to_anchor=(1,0.5),frameon=False)
    for ext in ('pdf','png'): fig.savefig(a.out/f'error_region_share.{ext}',dpi=210,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
