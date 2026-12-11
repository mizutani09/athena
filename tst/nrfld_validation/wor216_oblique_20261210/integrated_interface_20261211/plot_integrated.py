#!/usr/bin/env python3
"""Recreate the fixed-SMR interface prototype comparison figure."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'interface_diagnostic_20261211'))
from analyze_interface import profile  # noqa: E402


STYLES={
    'uniform_finest':('Uniform grid','0.35','--','o'),
    'published_interface':('Current SMR','#D55E00','-','s'),
    'quadratic_normal_current_tangent':('Quadratic normal only','#CC79A7','-','D'),
    'quadratic_normal_coarse_tangent':('Quadratic normal + coarse tangent','#0072B2','-','^'),
    'quadratic_normal_coarse_tangent_exact_jv':('Same flux, synchronized Jv','#009E73',':','v'),
}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    with a.summary.open(newline='') as f: rows=list(csv.DictReader(f))
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix',
                         'font.size':9,'axes.linewidth':.8,'pdf.fonttype':42})
    fig,ax=plt.subplots(1,2,figsize=(10,3.7))
    for method,(label,color,linestyle,marker) in STYLES.items():
        series=sorted((r for r in rows if r['method']==method),
                      key=lambda r:int(r['root_n']))
        if not series:continue
        ax[0].loglog([2*int(r['root_n']) for r in series],
                     [float(r['L1']) for r in series],label=label,
                     color=color,ls=linestyle,marker=marker,lw=1.3,ms=4.5)
    ax[0].set(xlabel='Finest resolution $2N$',ylabel='Volume-weighted $L_1(E_r)$',
              xlim=(60,134))
    ax[0].set_xticks([64,128],['64','128'])
    ax[0].xaxis.set_minor_locator(NullLocator())
    ax[0].legend(fontsize=6.5,loc='upper right')
    for method in ('uniform_finest','published_interface',
                   'quadratic_normal_current_tangent',
                   'quadratic_normal_coarse_tangent_exact_jv'):
        matches=[r for r in rows if r['method']==method and r['root_n']==str(32 if method=='uniform_finest' else 64)]
        if not matches:continue
        row=matches[0];label,color,linestyle,_=STYLES[method]
        if method=='uniform_finest':label='Uniform grid, $h=1/64$'
        x,e,_=profile(Path(row['run_path']))
        ax[1].semilogy(x,e,label=label,color=color,ls=linestyle,lw=1.25)
    for face in (.25,.75):ax[1].axvline(face,color='.65',lw=.7)
    ax[1].set(xlabel='$x$',ylabel=r'Mean absolute $E_{\rm r}$ error over $y,z$',
              xlim=(0,1),ylim=(1e-9,1e-4))
    ax[1].legend(fontsize=6.7,loc='upper center')
    fig.tight_layout()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.out)
    fig.savefig(a.out.with_suffix('.png'),dpi=200)


if __name__=='__main__':main()
