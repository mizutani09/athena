#!/usr/bin/env python3
"""Exact cell-average error of the fixed-lambda nonlinear simple wave."""
import csv
from pathlib import Path
import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
GAMMA=5./3.;RHO0=1.;P0=.6;ER0=2.;AMP=.5
A=GAMMA*P0/RHO0;B=(4./9.)*ER0/RHO0
NODES,WEIGHTS=np.polynomial.legendre.leggauss(16)


def potential(y):
    return 3*(np.sqrt(y*(A*y+B))+B/np.sqrt(A)*np.arcsinh(np.sqrt(A*y/B)))


def initial_state(x):
    rho=RHO0*(1.+AMP*np.sin(2*np.pi*x));r=rho/RHO0
    vel=potential(np.cbrt(r))-potential(1.)
    sound=np.sqrt(A*r**(GAMMA-1)+B*r**(1./3.))
    return rho,vel,sound


def exact_conserved(x,t):
    xi=x-np.sqrt(A+B)*t
    for _ in range(200):
        _,v,s=initial_state(xi)
        next_xi=x-(v+s)*t
        if np.max(np.abs(next_xi-xi))<2e-15:
            xi=next_xi;break
        xi=next_xi
    rho,v,_=initial_state(xi);r=rho/RHO0
    p=P0*r**GAMMA;er=ER0*r**(4./3.)
    return np.array([rho,rho*v,p/(GAMMA-1)+.5*rho*v*v,er])


def reference(x,n,t):
    quadrature=x[:,None]+NODES[None,:]/(2*n)
    rho,mom,eg,er=np.sum(exact_conserved(quadrature,t)*
        WEIGHTS[None,None,:]/2,axis=2)
    return np.stack((rho,(GAMMA-1)*(eg-.5*mom*mom/rho),mom/rho,er))


def load(tag,last=True):
    files=sorted((HERE/'raw'/tag).glob('*.prim_x_slice.*.athdf'))
    with h5py.File(files[-1 if last else 0]) as f:
        x=np.concatenate([v[2:-2] for v in f['x1v'][:]])
        q=np.concatenate([f['prim'][:,b,0,0,2:-2]
            for b in range(len(f['x1v']))],axis=1)
        order=np.argsort(x)
        return x[order],q[:,order],float(f.attrs['Time'])


def main():
    runs=list(csv.DictReader((HERE/'simple_wave_runs.csv').open()))
    rows=[]
    for run in runs:
        n=int(run['n']);case=int(run['case']);tag=run['tag']
        x,q,t=load(tag);_,q0,_=load(tag,last=False)
        ref=reference(x,n,t)
        en=lambda z:z[1]/(GAMMA-1)+.5*z[0]*np.sum(z[2:5]**2,axis=0)+z[5]
        for field,idx,ri in [('rho',0,0),('pressure',1,1),('velocity',2,2),('Er',5,3)]:
            d=q[idx]-ref[ri]
            rows.append(dict(n=n,case=case,field=field,time=t,
                l1=float(np.mean(np.abs(d))),linf=float(np.max(np.abs(d))),
                min_state=float(q[idx].min()),
                mass_rel=float((q[0].sum()-q0[0].sum())/q0[0].sum()),
                energy_rel=float((en(q).sum()-en(q0).sum())/en(q0).sum())))
    with (HERE/'simple_wave_errors.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for n in (64,128,256):
        q=[load(f'simple_wave_N{n}_case{c}')[1] for c in range(4)]
        print('n',n,'0=1',np.array_equal(q[0],q[1]),
              '2=3',np.array_equal(q[2],q[3]))


if __name__=='__main__':main()
