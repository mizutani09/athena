#!/usr/bin/env python3
"""Compare first frozen Schur solve histories with a strict discrete reference."""
import argparse
import csv
import math
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CHI = 2.99792458e10 / (3*1e-7*0.4) * 4000 / (4e10)**2
T0 = (4e10)**2 * 1e-7 * 0.4 / (4*2.99792458e10) / 4000 * 0.1


def gaussian(x,t):
    return 1e5/np.sqrt(4*np.pi*CHI*(t+T0))*np.exp(-(x-.5)**2/(4*CHI*(t+T0)))


def read_vectors(case):
    by_iter={}
    for f in (case/'history').glob('correction_rank*.csv'):
        for line in f.read_text().splitlines():
            solve,it,gid,i,value=line.split(',')
            if solve == '1':
                key=(int(gid),int(i))
                row=by_iter.setdefault(int(it),{})
                if key in row: raise RuntimeError(f'duplicate correction {key}')
                row[key]=float(value)
    keys=sorted(next(iter(by_iter.values())))
    if not keys or any(sorted(v)!=keys for v in by_iter.values()):
        raise RuntimeError(f'incomplete vector history: {case}')
    return keys,{i:np.array([v[k] for k in keys]) for i,v in by_iter.items()}


def read_history(case):
    rows=[]
    for line in (case/'stdout.log').read_text().splitlines():
        if line.startswith('[WOR221_HISTORY]'):
            d=dict(re.findall(r'(\w+)=([^\s]+)',line))
            rows.append(dict(iteration=int(d['iter']),projected=float(d['projected']),
                             true=float(d['true']),algorithm_matvec=int(d['algorithm_matvec']),
                             preconditioner_calls=int(d['preconditioner_calls'])))
    return rows


def read_final(case):
    f=sorted((case/'output').glob('*.athdf'))[-1]
    with h5py.File(f) as h:
        x=np.asarray(h['x1v']).reshape(-1)
        e=np.asarray(h['user_out_var'][1,:,0,0,:]).reshape(-1)/1e7
        t=float(h.attrs['Time'])
        dtype=str(h['user_out_var'].dtype)
    p=np.argsort(x)
    return x[p],e[p],t,dtype


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    ref_keys,ref_hist=read_vectors(a.run/'reference')
    ref=ref_hist[max(ref_hist)]
    x=np.array([(gid*8+i+0.5)/64 for gid,i in ref_keys])
    t=0.0062543267849653516
    init=gaussian(x,0)
    analytic=gaussian(x,t)
    rows=[]
    final=[]
    for label in ('fgmres_none','fgmres_mg','reference'):
        case=a.run/label
        keys,vecs=read_vectors(case)
        if keys!=ref_keys: raise RuntimeError('different distributed ordering')
        histories=read_history(case)
        if len(histories)!=len(vecs): raise RuntimeError('incomplete log history')
        for h in histories:
            v=vecs[h['iteration']]
            h.update(method=label,
                     discrete_relative_l2=float(np.linalg.norm(v-ref)/np.linalg.norm(ref)),
                     discrete_relative_linf=float(np.max(np.abs(v-ref))/np.max(np.abs(ref))),
                     provisional_analytic_l1=float(np.sum(np.abs(init+v-analytic))/np.sum(np.abs(analytic))))
            rows.append(h)
        xx,e,tt,dtype=read_final(case)
        if not np.array_equal(xx,x) or dtype!='float64' or abs(tt-t)>1e-12*t:
            raise RuntimeError('final profile mismatch')
        final.append(dict(method=label,steps=1,final_time=tt,
                          final_analytic_l1=float(np.sum(np.abs(e-analytic))/np.sum(np.abs(analytic))),
                          first_solve_iterations=max(vecs),
                          first_solve_true_residual=histories[-1]['true'],
                          first_solve_algorithm_matvec=histories[-1]['algorithm_matvec']+1,
                          first_solve_mg_vcycles=0 if label=='fgmres_none' else max(vecs)))
    with (a.out/'wor221_history.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (a.out/'wor221_final.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(final[0]));w.writeheader();w.writerows(final)
    plt.rcParams.update({'font.family':'serif','font.size':11,'axes.linewidth':1,
                         'lines.linewidth':1.5,'lines.markersize':4})
    fig,ax=plt.subplots(1,2,figsize=(9,3.5),constrained_layout=True)
    for label,display,marker in [('fgmres_none','FGMRES, no PC','o'),
                                 ('fgmres_mg','FGMRES + MG','s')]:
        rr=[r for r in rows if r['method']==label]
        it=[r['iteration'] for r in rr]
        ax[0].semilogy(it,[r['discrete_relative_l2'] for r in rr],
                       marker=marker,markevery=max(1,len(rr)//10),label=display)
        ax[1].semilogy(it,[r['true'] for r in rr],
                       marker=marker,markevery=max(1,len(rr)//10),label=display)
    ax[0].set(xlabel='Schur matrix-vector products / FGMRES iterations',
              ylabel=r'$\|\delta E_k-\delta E_*\|_2/\|\delta E_*\|_2$')
    ax[1].set(xlabel='FGMRES iterations',ylabel=r'True $\|b-Ax_k\|_2/\|b\|_2$')
    for axy in ax: axy.legend(frameon=False)
    fig.savefig(a.out/'wor221_uniform_convergence.pdf')
    fig.savefig(a.out/'wor221_uniform_convergence.png',dpi=180)
    print('reference_iter',max(ref_hist),'rows',len(rows))
    for r in final: print(r)


if __name__=='__main__': main()
