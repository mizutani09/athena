#!/usr/bin/env python3
"""Compare owner-synchronized closure ghosts with uniform-face alternatives."""
import argparse
import glob
import re
from pathlib import Path

import numpy as np

from analyze_evolved import solver_info
from analyze_oblique import measure, read_full, write_csv
from analyze_xd_convergence import restrict


def first_last(run):
    paths=sorted(glob.glob(str(run/'*.uov_x_final.*.athdf')))
    if len(paths)<2:
        raise RuntimeError(f'missing initial/final output: {run}')
    return read_full(paths[0]),read_full(paths[-1])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    rows=[];comp=[];states={}
    for contrast in ('r3_short','r100_short'):
        for n,block,methods in ((64,16,('A','B','D','E_owner_ghost')),
                                (64,32,('E_owner_ghost',)),
                                (128,32,('A','B','D','E_owner_ghost'))):
            for method in methods:
                run=args.root/'evolved_owner'/f'{contrast}_n{n}_b{block}_{method}'
                initial,final=first_last(run)
                states[contrast,n,block,method]=final
                m0=measure(*initial);m=measure(*final)
                m.update(contrast=contrast,n=n,block=block,method=method,
                         mass_rel=(m['mass']-m0['mass'])/m0['mass'],
                         energy_rel=(m['energy']-m0['energy'])/m0['energy'])
                m.update(solver_info(run/'run.log'))
                match=re.search(r'cpu time used\s*=\s*([0-9.eE+-]+)',
                                (run/'run.log').read_text())
                m['rank0_cpu_s']=float(match.group(1)) if match else float('nan')
                rows.append(m)
        pairs=[((contrast,64,16,'E_owner_ghost'),(contrast,64,16,m))
               for m in ('A','B','D')]
        pairs += [((contrast,64,16,'E_owner_ghost'),
                   (contrast,64,32,'E_owner_ghost'))]
        pairs += [((contrast,128,32,'E_owner_ghost'),
                   (contrast,128,32,m)) for m in ('A','B','D')]
        if contrast=='r3_short':
            old=args.root/'evolved_oblique'/'r3_short_block16_C'
            states[contrast,64,16,'C_old']=first_last(old)[-1]
            pairs.append(((contrast,64,16,'E_owner_ghost'),
                          (contrast,64,16,'C_old')))
        for method in ('A','D'):
            old=args.root/'evolved_convergence'/f'{contrast}_n128_{method}'
            states[contrast,128,32,method+'_old']=first_last(old)[-1]
            pairs.append(((contrast,128,32,'E_owner_ghost'),
                          (contrast,128,32,method+'_old')))
        for left,right in pairs:
            ta,_,a=states[left];tb,_,b=states[right]
            if abs(ta-tb)>1e-14:raise RuntimeError('time mismatch')
            for q in ('rho','vel1','vel2','Pgas','Erad','lambda'):
                delta=np.abs(a[q]-b[q])
                comp.append(dict(contrast=contrast,left='_'.join(map(str,left)),
                                 right='_'.join(map(str,right)),quantity=q,
                                 L1=float(delta.mean()),Linf=float(delta.max())))
        for method in ('A','B','D','E_owner_ghost'):
            _,_,coarse=states[contrast,64,16,method]
            _,_,fine=states[contrast,128,32,method]
            for q in ('rho','vel1','vel2','Pgas','Erad','lambda'):
                delta=np.abs(coarse[q]-restrict(fine[q],2))
                comp.append(dict(contrast=contrast,
                                 left=f'{contrast}_64_16_{method}',
                                 right=f'{contrast}_128_32_{method}_restricted',
                                 quantity=q,L1=float(delta.mean()),
                                 Linf=float(delta.max())))
    write_csv(args.output_dir/'xd_owner_metrics.csv',rows)
    write_csv(args.output_dir/'xd_owner_comparison.csv',comp)
    for r in rows:
        print(r['contrast'],r['n'],r['block'],r['method'],
              'rho_min',r['rho_min'],'cpu_s',r['rank0_cpu_s'],
              'Newton_fail',r['newton_fail'])
    for r in comp:
        if r['quantity']=='rho':
            print(r['contrast'],r['left'],r['right'],'rho_L1',r['L1'],
                  'rho_Linf',r['Linf'])


if __name__=='__main__':main()
