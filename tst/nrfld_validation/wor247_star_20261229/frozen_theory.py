#!/usr/bin/env python3
"""Exact frozen-coefficient primitive Jacobian and trial wave estimates."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from run_fixed import closure, eigen, HERE, RHO, P, ER, GAMMA


def main():
    rows=[]
    for r in (0.,1.,3.,8.745,10.,100.):
        lam,alpha=closure(r)
        for unorm in (-1.,-.5,0.,.5,1.):
            c0=np.sqrt((GAMMA*P+lam*alpha*ER)/RHO)
            u=unorm*c0
            # q=(rho,u,p,Er), frozen lambda and alpha.
            matrix=np.array([[u,RHO,0.,0.],
                             [0.,u,1./RHO,lam/RHO],
                             [0.,GAMMA*P,u,0.],
                             [0.,alpha*ER,0.,(alpha-lam)*u]])
            eigvals=np.sort(np.linalg.eigvals(matrix).real)
            assert np.max(np.abs(np.linalg.eigvals(matrix).imag))<1e-12
            eps=alpha-1-lam
            c1=np.sqrt((GAMMA*P+lam*(1+lam)*ER)/RHO)
            c3=np.sqrt((GAMMA*P+lam*alpha*ER)/RHO)
            for family, exact, sign in ((-1,eigvals[0],-1),(1,eigvals[-1],1)):
                branch=eigen(r,unorm,family)
                assert abs(exact-branch['speed'])<1e-11
                for mode,c in (("C1",c1),("C2",c1),("C3",c3)):
                    rows.append(dict(R0=r,lambda0=lam,alpha=alpha,epsilon=eps,
                        u_over_c=unorm,family=family,mode=mode,
                        exact_speed=exact,estimated_speed=u+sign*c,
                        speed_error=(u+sign*c)-exact,
                        exact_erad_exponent=branch['erad_ratio'],
                        trial_exponent=(1+lam if mode=='C1' else alpha),
                        exponent_error=(1+lam if mode=='C1' else alpha)-branch['erad_ratio']))
    out=HERE/'frozen_characteristics.csv'
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),sharex=True)
    for mode,style in (("C1","o-"),("C2","s--"),("C3","^-")):
        sub=[x for x in rows if x['R0']==8.745 and x['family']==1 and x['mode']==mode]
        axs[0].plot([x['u_over_c'] for x in sub],[x['speed_error'] for x in sub],style,label=mode)
        axs[1].plot([x['u_over_c'] for x in sub],[x['exponent_error'] for x in sub],style,label=mode)
    axs[0].set(ylabel=r'$\hat s_+-s_+$',xlabel=r'$u_0/c_0$')
    axs[1].set(ylabel=r'$\beta-\delta\ln E_r/\delta\ln\rho$',xlabel=r'$u_0/c_0$')
    for ax in axs:ax.axhline(0,color='k',lw=.6);ax.grid(alpha=.2)
    axs[0].legend()
    fig.tight_layout();fig.savefig(HERE/'frozen_characteristics.pdf');fig.savefig(HERE/'frozen_characteristics.png',dpi=180)
    for unorm in (0.,.5,1.):
        print('R=8.745 u/c=',unorm)
        for x in rows:
            if x['R0']==8.745 and x['u_over_c']==unorm and x['family']==1:
                print(x['mode'],x['speed_error'],x['exponent_error'])


if __name__=='__main__':main()
