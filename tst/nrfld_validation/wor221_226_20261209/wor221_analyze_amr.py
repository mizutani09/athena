#!/usr/bin/env python3
"""Analyze the WOR-221 one-step static-AMR cosine solver pilot."""
import argparse
import csv
import hashlib
import math
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def records(text, marker):
    return [dict(re.findall(r'(\w+)=([^\s]+)', line))
            for line in text.splitlines() if line.startswith(marker)]


def data(path):
    with h5py.File(path) as h:
        if h['user_out_var'].dtype != np.dtype('float64'):
            raise ValueError('Double precision HDF required')
        names = [x.decode() if isinstance(x, bytes) else str(x)
                 for x in h.attrs['VariableNames']]
        u = np.asarray(h['user_out_var'][names.index('Er')], float)
        x1f = np.asarray(h['x1f'], float)
        x2f = np.asarray(h['x2f'], float)
        x3f = np.asarray(h['x3f'], float)
        levels = np.asarray(h['Levels'])
        loc = np.asarray(h['LogicalLocations'])
        return u,x1f,x2f,x3f,levels,loc,float(h.attrs['Time'])


def analytic(ref):
    u,x1f,x2f,x3f,levels,loc,t = ref
    c_code = 2.99792458e10 / math.sqrt(1e7 / 1e-7)
    sigma = 4.0*4e10*1e-7
    mu = c_code/(3*sigma)*(2*math.pi)**2
    decay = 1/(1+mu*t)
    x = (x1f[:,1:]+x1f[:,:-1])/2
    dx = np.diff(x1f)
    exact = 1+.05*decay*np.sinc(dx)*np.cos(2*math.pi*x)
    exact = np.broadcast_to(exact[:,None,None,:],u.shape)
    volumes = (np.diff(x3f)[:,:,None,None]
               *np.diff(x2f)[:,None,:,None]
               *dx[:,None,None,:])
    return exact,volumes,decay


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    labels=['fgmres_none','fgmres_mg','mg']
    datasets={}
    for label in labels:
        case=a.run/label
        path=next((case/'output').glob('*.fields.00001.athdf'))
        datasets[label]=data(path)
    ref=datasets['fgmres_none']
    exact,volumes,decay=analytic(ref)
    refu=ref[0]
    if not np.all(np.isfinite(refu)) or refu.min()<=0:
        raise RuntimeError('bad reference field')
    rows=[]
    for label in labels:
        case=a.run/label
        u,x1f,x2f,x3f,levels,loc,t=datasets[label]
        if not np.array_equal(ref[4],levels) or not np.array_equal(ref[5],loc):
            raise RuntimeError('AMR layouts differ')
        if t != ref[-1]:
            raise RuntimeError('final times differ')
        log=(case/'stdout.log').read_text()
        nr=[r for r in records(log,'[NR] status=') if r.get('stage')=='0']
        lin=records(log,'[LINEAR_FGMRES]')
        if len(nr)!=1 or nr[0]['status']!='converged':
            raise RuntimeError(f'Newton failure: {label}')
        if label.startswith('fgmres') and (len(lin)!=1 or
          float(lin[0]['relative_residual'])>float(lin[0]['target'])):
            raise RuntimeError(f'FGMRES failure: {label}')
        row=dict(solver=label,physical_time=t,root_nx=64,leaf_cells=u.size,
                 block_count=len(levels),min_radiation_energy=float(u.min()),
                 analytic_l1=float(np.sum(abs(u-exact)*volumes)/np.sum(volumes)),
                 analytic_linf=float(np.max(abs(u-exact))),
                 discrete_reference_relative_l1=float(np.sum(abs(u-refu)*volumes)/np.sum(abs(refu)*volumes)),
                 discrete_reference_relative_linf=float(np.max(abs(u-refu))/np.max(abs(refu))),
                 newton_iterations=int(nr[0]['iterations']),
                 newton_final_l2=float(nr[0]['final_l2']),
                 newton_final_max=float(nr[0]['final_max']),
                 fgmres_iterations=int(lin[0]['iterations']) if lin else '',
                 true_linear_residual=float(lin[0]['relative_residual']) if lin else '',
                 hdf_sha256=sha(next((case/'output').glob('*.fields.00001.athdf'))),
                 input_sha256=sha(case/'input.used'))
        rows.append(row)
    with (a.out/'wor221_amr_solver_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    with (a.out/'wor221_amr_profile.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['x','level','reference','analytic','fgmres_mg','mg'])
        x=(ref[1][:,1:]+ref[1][:,:-1])/2
        for b in range(len(x)):
            for i in range(x.shape[1]):
                w.writerow([x[b,i],ref[4][b],refu[b,:,:,i].mean(),
                    exact[b,:,:,i].mean(),datasets['fgmres_mg'][0][b,:,:,i].mean(),
                    datasets['mg'][0][b,:,:,i].mean()])
    plt.rcParams.update({'font.family':'serif','font.size':11,'axes.linewidth':1,
                         'lines.linewidth':1.5,'lines.markersize':4})
    fig,ax=plt.subplots(figsize=(7,3.5),constrained_layout=True)
    xs=[];ys=[];ls=[]
    x=(ref[1][:,1:]+ref[1][:,:-1])/2
    err=refu-exact
    for b in range(len(x)):
        for i in range(x.shape[1]):
            xs.append(x[b,i]);ys.append(float(err[b,:,:,i].mean()));ls.append(ref[4][b])
    for level,marker in [(0,'o'),(1,'s')]:
        mask=np.asarray(ls)==level
        ax.scatter(np.asarray(xs)[mask],np.asarray(ys)[mask],s=13,marker=marker,
                   label=f'Level {level}')
    for pos in [.25,.75]:ax.axvline(pos,color='0.5',linestyle='--',linewidth=1)
    ax.set(xlabel='$x$',ylabel=r'$E_r-E_{r,\mathrm{BE\ continuum}}$')
    ax.legend(frameon=False)
    fig.savefig(a.out/'wor221_amr_spatial_error.pdf')
    fig.savefig(a.out/'wor221_amr_spatial_error.png',dpi=180)
    print(f'decay={decay:.12g}')
    for row in rows:print(row)


if __name__=='__main__':main()
