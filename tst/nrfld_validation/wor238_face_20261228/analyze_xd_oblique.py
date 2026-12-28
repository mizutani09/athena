#!/usr/bin/env python3
"""Analyze XD 3-D oblique pulse runs at matched final physical times."""
import argparse
import csv
import glob
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_evolved import solver_info
from analyze_oblique import measure, read_full, write_csv


def first_last(run):
    files=sorted(glob.glob(str(run/'*.uov_x_final.*.athdf')))
    if len(files)<2: raise RuntimeError(f'missing HDF5: {run}')
    return read_full(files[0]),read_full(files[-1])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    cases={};metrics=[];comparisons=[]
    for contrast,methods in (('r3_short','ABCD'),('r3_long','ABCD'),
                             ('r100_short','AD')):
        for layout in ('block32','block16'):
            for method in methods:
                key=(contrast,layout,method)
                run=args.root/'_'.join(key)
                first,last=first_last(run);cases[key]=last
                m0=measure(*first);m1=measure(*last)
                m1.update(contrast=contrast,layout=layout,method=method,
                          mass_rel=(m1['mass']-m0['mass'])/m0['mass'],
                          energy_rel=(m1['energy']-m0['energy'])/m0['energy'])
                m1.update(solver_info(run/'run.log'))
                s=(run/'run.log').read_text()
                cpu=re.search(r'cpu time used\s*=\s*([0-9.eE+-]+)',s)
                m1['rank0_cpu_s']=float(cpu.group(1)) if cpu else float('nan')
                metrics.append(m1)
        pairs=[((contrast,'block32',m),(contrast,'block16',m)) for m in methods]
        pairs += [((contrast,'block16','A'),(contrast,'block16',m))
                  for m in methods if m!='A']
        for left,right in pairs:
            ta,_,a=cases[left];tb,_,b=cases[right]
            if abs(ta-tb)>1e-14: raise RuntimeError('time mismatch')
            for q in ('rho','vel1','Pgas','Erad','lambda'):
                delta=np.abs(a[q]-b[q]);scale=max(np.ptp(a[q]),1e-300)
                comparisons.append(dict(contrast=contrast,left='_'.join(left),
                                        right='_'.join(right),quantity=q,
                                        L1=float(np.mean(delta)),
                                        Linf=float(np.max(delta)),
                                        L1_over_span=float(np.mean(delta)/scale)))
        _,_,a=cases[contrast,'block16','A'];_,_,d=cases[contrast,'block16','D']
        fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
        for ax,title,field in zip(axes,('A: Erad','D: Erad','D - A'),
                                  (a['Erad'][0],d['Erad'][0],
                                   d['Erad'][0]-a['Erad'][0])):
            im=ax.imshow(field,origin='lower',aspect='equal',extent=(0,2,0,1))
            ax.set(title=title,xlabel='x',ylabel='y');fig.colorbar(im,ax=ax)
        fig.savefig(args.output_dir/f'xd_oblique_{contrast}.png',dpi=160)
        plt.close(fig)
    write_csv(args.output_dir/'xd_oblique_metrics.csv',metrics)
    write_csv(args.output_dir/'xd_oblique_comparison.csv',comparisons)
    for r in metrics:
        print(r['contrast'],r['layout'],r['method'],
              f"lammin={r['lambda_min']:.6g}",f"Ermin={r['Erad_min']:.6g}",
              f"mass={r['mass_rel']:.3g}",f"energy={r['energy_rel']:.3g}",
              f"NRfail={r['newton_fail']}")

if __name__=='__main__': main()
