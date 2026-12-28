#!/usr/bin/env python3
"""Analyze common-time XD high-resolution x-pulse runs."""
import argparse
import csv
import glob
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_evolved import read_profile, metrics, solver_info


def output_pair(run):
    files=sorted(glob.glob(str(run/'*.uov_x_final.*.athdf')))
    if len(files)<2: raise RuntimeError(f'No initial/final output: {run}')
    return read_profile(files[0]),read_profile(files[-1])


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    cases={};rows=[]
    for contrast,methods in (('r3','ABCD'),('r100','AD')):
        for layout in ('block32','block16'):
            for method in methods:
                run=args.root/f'{contrast}_{layout}_{method}'
                first,last=output_pair(run);cases[contrast,layout,method]=(first,last)
                m0=metrics(first);m1=metrics(last)
                m1.update(contrast=contrast,layout=layout,method=method,
                          mass_rel=(m1['mass']-m0['mass'])/m0['mass'],
                          energy_rel=(m1['energy']-m0['energy'])/m0['energy'])
                m1.update(solver_info(run/'run.log'))
                s=(run/'run.log').read_text()
                cpu=re.search(r'cpu time used\s*=\s*([0-9.eE+-]+)',s)
                m1['rank0_cpu_s']=float(cpu.group(1)) if cpu else float('nan')
                rows.append(m1)
    write_csv(args.output_dir/'xd_highres_metrics.csv',rows)
    comparisons=[]
    for contrast,methods in (('r3','ABCD'),('r100','AD')):
        pairs=[((contrast,'block32',m),(contrast,'block16',m)) for m in methods]
        pairs += [((contrast,'block16','A'),(contrast,'block16',m))
                  for m in methods if m!='A']
        for left,right in pairs:
            pa=cases[left][-1];pb=cases[right][-1]
            ta,xa,_,a=pa;tb,xb,_,b=pb
            if abs(ta-tb)>1e-14 or not np.array_equal(xa,xb):
                raise RuntimeError(f'Unequal time/grid {left} {right}')
            for q in ('rho','vel1','Pgas','Erad','lambda'):
                delta=np.abs(a[q]-b[q]);scale=max(np.ptp(a[q]),1e-300)
                comparisons.append(dict(contrast=contrast,left='_'.join(left),
                                        right='_'.join(right),quantity=q,
                                        L1=float(np.mean(delta)),
                                        Linf=float(np.max(delta)),
                                        L1_over_span=float(np.mean(delta)/scale)))
    write_csv(args.output_dir/'xd_highres_comparison.csv',comparisons)
    for contrast in ('r3','r100'):
        fig,ax=plt.subplots(2,1,figsize=(7,5),sharex=True,layout='constrained')
        methods='ABCD' if contrast=='r3' else 'AD'
        for method in methods:
            _,x,_,d=cases[contrast,'block16',method][-1]
            ax[0].plot(x,d['Erad'],label=method)
            ax[1].plot(x,d['lambda'],label=method)
        ax[0].set(ylabel='Erad (erg cm$^{-3}$)')
        ax[1].set(xlabel='x (cm)',ylabel='$\\lambda$')
        ax[0].legend();ax[1].legend()
        fig.savefig(args.output_dir/f'xd_highres_{contrast}.png',dpi=160)
        plt.close(fig)
    for r in rows:
        print(r['contrast'],r['layout'],r['method'],
              f"Ermin={r['Erad_min']:.6g}",f"lammin={r['lambda_min']:.6g}",
              f"mass={r['mass_rel']:.3g}",f"energy={r['energy_rel']:.3g}",
              f"NRfail={r['newton_fail']}",f"linearmax={r['linear_residual_max']:.3g}")

if __name__=='__main__':main()
