#!/usr/bin/env python3
"""Plot global L1/L2 and five directly comparable x-resolved RMS profiles."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import h5py
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'interface_diagnostic_20261211'))
from analyze_interface import exact, AM  # noqa: E402


STYLES={
    'uniform_finest':('Uniform (all fine cells)','0.38','--','o'),
    'published_interface':('Current SMR','#D55E00','-','s'),
    'quadratic_normal_coarse_tangent_exact_jv':('Quadratic interface SMR','#009E73','-','^'),
}


def rms_profile(run: Path) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """At each x, return sqrt(volume mean of the squared cell-average error)."""
    hdf=sorted(run.glob('*.fields.*.athdf'))[-1]
    accum:dict[float,list[float]]={}
    with h5py.File(hdf) as f:
        names=[v.decode() if isinstance(v,bytes) else v
               for v in f.attrs['VariableNames']]
        index=names.index('Er')
        for block in range(len(f['Levels'])):
            edges=[np.asarray(f[f'x{axis}f'][block],dtype=float)
                   for axis in (1,2,3)]
            value=np.asarray(f['user_out_var'][index,block],dtype=float)
            squared=(value-exact(edges,AM))**2
            widths=[np.diff(edge) for edge in edges]
            centers=.5*(edges[0][:-1]+edges[0][1:])
            area=widths[2][:,None]*widths[1][None,:]
            for i,center in enumerate(centers):
                dx=float(widths[0][i])
                volume=float(np.sum(area)*dx)
                total=float(np.sum(squared[:,:,i]*area)*dx)
                key=round(float(center),13)
                entry=accum.setdefault(key,[0.,0.,dx])
                if abs(entry[2]-dx)>1e-12:
                    raise ValueError(f'mixed x-width at x={center} in {run}')
                entry[0]+=total
                entry[1]+=volume
    xs=np.array(sorted(accum))
    rms=np.array([np.sqrt(accum[x][0]/accum[x][1]) for x in xs])
    dx=np.array([accum[x][2] for x in xs])
    return xs,rms,dx


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--summary',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    with args.summary.open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    selected={(r['method'],int(r['root_n'])):r for r in rows
              if r['method'] in STYLES}
    expected={(method,n) for method in STYLES for n in (32,64)}
    if set(selected)!=expected:
        raise ValueError(f'missing or duplicate selected runs: {expected-set(selected)}')
    legacy_summary=(Path(__file__).resolve().parents[1]/'volume_20261211'/
                    'results'/'summary.csv')
    with legacy_summary.open(newline='') as stream:
        legacy=[r for r in csv.DictReader(stream)
                if r['run_name']=='m1_1_1_l1_1p75_1p75_s1_n64_smr_off'
                and r['kind']=='smr_off' and r['root_n']=='64'
                and r['mode']=='(1, 1, 1)' and r['slab_normal']=='1']
    if len(legacy)!=1:
        raise ValueError(f'expected one matching legacy run in {legacy_summary}')
    selected[('legacy_tangent_off',64)]=legacy[0]
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix',
                         'font.size':9,'axes.linewidth':.8,'pdf.fonttype':42})
    fig=plt.figure(figsize=(10.5,6.3))
    grid=fig.add_gridspec(2,2,width_ratios=(1,1.35))
    left_top=fig.add_subplot(grid[0,0])
    left_bottom=fig.add_subplot(grid[1,0])
    right=fig.add_subplot(grid[:,1])
    for method,(label,color,linestyle,marker) in STYLES.items():
        series=[selected[(method,n)] for n in (32,64)]
        for axis,metric in ((left_top,'L1'),(left_bottom,'L2')):
            axis.loglog([64,128],[float(r[metric]) for r in series],
                        label=label,color=color,ls=linestyle,
                        marker=marker,lw=1.3,ms=4.8)
    for axis,metric in ((left_top,'L1'),(left_bottom,'L2')):
        axis.set(xlim=(60,134),ylabel=f'Global volume-weighted ${metric}(E_r)$')
        axis.set_xticks([64,128],['64','128'])
        axis.xaxis.set_minor_locator(NullLocator())
    left_bottom.set_xlabel('Finest resolution $2N$')
    left_top.legend(fontsize=7.2,loc='upper right')
    profile_rows=[]
    profiles=(
        ('uniform_finest',32,'Uniform $N_x=64$','0.48','--'),
        ('uniform_finest',64,'Uniform $N_x=128$','0.12',':'),
        ('legacy_tangent_off',64,'Legacy SMR, tangent off $64\\to128$','#7B61A8','-.'),
        ('published_interface',64,'Current SMR, tangent on $64\\to128$','#D55E00','-'),
        ('quadratic_normal_coarse_tangent_exact_jv',64,
         'Quadratic SMR $64\\to128$','#009E73','-'),
    )
    for method,n,label,color,linestyle in profiles:
        run=Path(selected[(method,n)]['run_path'])
        x,rms,dx=rms_profile(run)
        right.semilogy(x,rms,color=color,ls=linestyle,lw=1.35,label=label)
        profile_rows.extend({'root_n':n,'finest_n':2*n,'method':method,
                             'x':float(xi),'rms_over_yz':float(ei),
                             'dx':float(hi),'run_path':str(run)}
                            for xi,ei,hi in zip(x,rms,dx))
    right.axvspan(.25,.75,color='#e9f4ee',alpha=.8,zorder=-2)
    for face in (.25,.75):right.axvline(face,color='.6',lw=.7)
    right.set(xlim=(0,1),ylim=(1e-9,8e-4),xlabel='$x$ (shaded: refined region in SMR)',
              ylabel=r'$x$-slice RMS error over $y,z$')
    right.set_title('Uniform $N_x=64,128$ and SMR base $64$, finest $128$',fontsize=9)
    right.legend(fontsize=7.1,loc='upper center')
    fig.tight_layout()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix('.png'),dpi=200)
    with (args.out.parent/'integrated_rms_profiles.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=profile_rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(profile_rows)


if __name__=='__main__':main()
