#!/usr/bin/env python3
"""Analyze matched central-cube SMR runs against a uniform numerical reference."""
import argparse
import csv
import re
from pathlib import Path

import h5py
import numpy as np


def snapshot(directory, which):
    paths = sorted(directory.glob('*.fields.*.athdf'))
    if len(paths) != 2:
        raise ValueError((directory, paths))
    return paths[which]


def uniform(path):
    with h5py.File(path) as h:
        n = int(h.attrs['RootGridSize'][0])
        assert np.all(h['Levels'][:] == 0)
        data = np.full((n,n,n), np.nan)
        for b in range(len(h['Levels'])):
            z,y,x = [round(float(h[f'x{i}f'][b,0])*n) for i in (3,2,1)]
            data[z:z+8,y:y+8,x:x+8] = h['user_out_var'][0,b]
        assert np.isfinite(data).all()
        return data


def ref_block(ref, h, b):
    n = ref.shape[0]
    edges = [h[f'x{i}f'][b] for i in (3,2,1)]
    starts = [round(n*float(e[0])) for e in edges]
    factors = [round(n*float(e[1]-e[0])) for e in edges]
    if min(factors) < 1:
        raise ValueError('reference is coarser than target')
    z,y,x = starts
    fz,fy,fx = factors
    patch = ref[z:z+8*fz,y:y+8*fy,x:x+8*fx]
    return patch.reshape(8,fz,8,fy,8,fx).mean((1,3,5))


def metrics(path, ref):
    accum = np.zeros(3)
    volumes = {'all':0., 'inside':0., 'outside':0., 'band':0.}
    errors = {key:0. for key in volumes}
    min_er = np.inf
    max_rho = -np.inf
    min_rho = np.inf
    with h5py.File(path) as h:
        for b in range(len(h['Levels'])):
            value = np.asarray(h['user_out_var'][0,b])
            rho = np.asarray(h['user_out_var'][1,b])
            min_er=min(min_er,float(value.min()))
            min_rho=min(min_rho,float(rho.min()))
            max_rho=max(max_rho,float(rho.max()))
            difference=np.abs(value-ref_block(ref,h,b))
            dx=[float(h[f'x{i}f'][b,1]-h[f'x{i}f'][b,0]) for i in (3,2,1)]
            vol=np.prod(dx)
            accum[0] += difference.sum()*vol
            accum[1] += (difference**2).sum()*vol
            accum[2] = max(accum[2],difference.max())
            centers=[.5*(h[f'x{i}f'][b,1:]+h[f'x{i}f'][b,:-1]) for i in (3,2,1)]
            zz,yy,xx=np.meshgrid(*centers,indexing='ij')
            inside=((xx>=.25)&(xx<.75)&(yy>=.25)&(yy<.75)&(zz>=.25)&(zz<.75))
            # Physical width 1/16 around any interface, restricted to the
            # other two coordinates within the refined cube.
            band=(((np.abs(xx-.25)<=.0625)|(np.abs(xx-.75)<=.0625))
                  & (yy>=.25)&(yy<.75)&(zz>=.25)&(zz<.75))
            band|=(((np.abs(yy-.25)<=.0625)|(np.abs(yy-.75)<=.0625))
                   & (xx>=.25)&(xx<.75)&(zz>=.25)&(zz<.75))
            band|=(((np.abs(zz-.25)<=.0625)|(np.abs(zz-.75)<=.0625))
                   & (xx>=.25)&(xx<.75)&(yy>=.25)&(yy<.75))
            for name,mask in [('all',np.ones(value.shape,dtype=bool)),
                              ('inside',inside),('outside',~inside),('band',band)]:
                volumes[name]+=mask.sum()*vol
                errors[name]+=difference[mask].sum()*vol
    if abs(volumes['all']-1)>1e-10:
        raise ValueError(volumes)
    out={'L1':accum[0], 'L2':np.sqrt(accum[1]), 'Linf':accum[2],
         'min_Er':min_er, 'min_rho':min_rho,'max_rho':max_rho}
    for name in volumes:
        out[f'L1_{name}']=errors[name]/volumes[name]
        out[f'L1_contribution_{name}']=errors[name]
        out[f'volume_{name}']=volumes[name]
    return out


def solver(directory):
    log=(directory/'mpi-0.log').read_text()
    nr=re.findall(r'\[NR\] status=(\w+) iterations=(\d+)',log)
    nr=[(s,int(n)) for s,n in nr if s!='dt_zero_initialization']
    fg=[(int(n),float(r)) for n,r in re.findall(
        r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)',log)]
    hst=np.loadtxt(next(directory.glob('*.hst')),comments='#')
    return {'steps':len(nr),'converged':all(s=='converged' for s,n in nr),
            'newton_iterations':sum(n for s,n in nr),
            'fgmres_iterations':sum(n for n,r in fg),
            'max_true_linear_relative_residual':max((r for n,r in fg),default=np.nan),
            'Er_relative_drift':float(np.max(np.abs(hst[:,11]-hst[0,11]))/abs(hst[0,11])),
            'retry_count':log.count('[NR_TANGENTIAL_FULL_RETRY]')}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    rows=[]
    for problem in ('constant','cube10','sharp_cube10'):
        for nref in (64,128):
            refdir=args.root/f'main_{problem}_uniform{nref}_uniform'
            if not (refdir/'status.txt').exists():
                continue
            ref=uniform(snapshot(refdir,-1))
            initial=uniform(snapshot(refdir,0))
            for n in (32,64):
                if 2*n>nref:
                    continue
                for method in ('current','littlepi','cellavg'):
                    directory=args.root/f'main_{problem}_smr{n}_{method}'
                    if not (directory/'status.txt').exists():
                        continue
                    row={'problem':problem,'root_N':n,'finest_N':2*n,'method':method,
                         'reference':f'uniform_N{nref}'}
                    row.update(metrics(snapshot(directory,-1),ref))
                    row['initial_Linf']=metrics(snapshot(directory,0),initial)['Linf']
                    row.update(solver(directory))
                    rows.append(row)
            if nref==128:
                control=args.root/f'main_{problem}_uniform64_uniform'
                row={'problem':problem,'root_N':64,'finest_N':64,
                     'method':'uniform64','reference':'uniform_N128'}
                row.update(metrics(snapshot(control,-1),ref))
                row['initial_Linf']=metrics(snapshot(control,0),initial)['Linf']
                row.update(solver(control))
                rows.append(row)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    for r in rows:
        print(r['problem'],r['root_N'],r['method'],r['L1'],r['L1_inside'],
              r['L1_outside'],r['L1_band'],r['min_Er'],r['newton_iterations'],
              r['fgmres_iterations'],r['Er_relative_drift'])


if __name__=='__main__':
    main()
