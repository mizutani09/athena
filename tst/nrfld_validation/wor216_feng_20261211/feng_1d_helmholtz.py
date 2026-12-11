#!/usr/bin/env python3
"""Independent reproduction of Feng et al. (2018), Section 3.5.1, Table 1.

The unknowns are cell-center point values on a two-level composite grid.
No Athena++ source is imported. QIF/LIF use one shared face flux; CI uses
separately interpolated coarse and fine face fluxes as in Eqs. 3.24-3.27.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


PAPER = {
    "LIF": {8: 7.730e-2, 16: 2.592e-2, 32: 6.852e-3,
            64: 1.735e-3, 128: 4.354e-4, 256: 1.089e-4,
            512: 2.724e-5},
    "QIF": {8: 1.068e-1, 16: 3.353e-2, 32: 8.764e-3,
            64: 2.214e-3, 128: 5.547e-4, 256: 1.387e-4,
            512: 3.469e-5},
    "CI": {8: 1.700e-1, 16: 4.165e-2, 32: 1.003e-2,
           64: 2.453e-3, 128: 6.059e-4, 256: 1.505e-4,
           512: 3.751e-5},
}


def exact(x: np.ndarray) -> np.ndarray:
    a=np.pi*x/2
    return np.cos(np.pi*np.sin(a))


def forcing(x: np.ndarray,contrast:float=1.,profile:str='constant') -> np.ndarray:
    a=np.pi*x/2
    b=np.pi*np.sin(a)
    second=(np.pi**3/4)*np.sin(a)*np.sin(b) - \
           (np.pi**4/4)*np.cos(a)**2*np.cos(b)
    first=-(np.pi**2/2)*np.sin(b)*np.cos(a)
    m,dm=coefficient(x,contrast,profile)
    return np.cos(b)-dm*first-m*second


def coefficient(x:np.ndarray|float,contrast:float,profile:str):
    x=np.asarray(x)
    if profile=='constant':return np.ones_like(x),np.zeros_like(x)
    if profile=='smooth':
        exponent=np.log(contrast)*np.sin(np.pi*x/2)**2
        m=np.exp(exponent)
        return m,m*np.log(contrast)*(np.pi/2)*np.sin(np.pi*x)
    if profile=='interface_peak':
        # Deliberately under-resolved at small N; probes Eq. (3.28).
        sigma=.01
        z=(x-.5)/sigma
        e=np.exp(-z*z)
        return 1+(contrast-1)*e,(contrast-1)*e*(-2*z/sigma)
    raise ValueError(profile)


def combine(*terms: tuple[float,dict[int,float]]) -> dict[int,float]:
    result:dict[int,float]={}
    for scale,term in terms:
        for index,value in term.items():
            result[index]=result.get(index,0.)+scale*value
    return result


def face_flux(left:dict[int,float],right:dict[int,float],distance:float,
              m:float=1.
              ) -> dict[int,float]:
    return combine((m/distance,left),(-m/distance,right))


def matrix(n:int,method:str,contrast:float=1.,profile:str='constant'):
    if n<8 or n%4:
        raise ValueError('root N must be divisible by four and at least eight')
    if method not in PAPER:
        raise ValueError(method)
    H=2/n
    h=H/2
    m=n//4
    count=2*m+n
    x=np.concatenate(((np.arange(m)+.5)*H,
                      .5+(np.arange(n)+.5)*h,
                      1.5+(np.arange(m)+.5)*H))
    widths=np.concatenate((np.full(m,H),np.full(n,h),np.full(m,H)))
    a=lil_matrix((count,count),dtype=float)
    a.setdiag(np.ones(count))

    def add_flux(left:int,right:int,flux:dict[int,float],
                 coarse_flux:dict[int,float]|None=None)->None:
        # +div F on the left, -div F on the right.
        left_flux=coarse_flux if coarse_flux is not None else flux
        for k,v in left_flux.items():a[left,k]+=v/widths[left]
        for k,v in flux.items():a[right,k]-=v/widths[right]

    def mface(left:int,right:int)->float:
        face=x[left]+widths[left]/2
        return float(coefficient(face,contrast,profile)[0])

    for left in range(m-1):
        add_flux(left,left+1,face_flux({left:1.},{left+1:1.},H,
                                      mface(left,left+1)))
    for left in range(m,m+n-1):
        add_flux(left,left+1,face_flux({left:1.},{left+1:1.},h,
                                      mface(left,left+1)))
    for left in range(m+n,count-1):
        add_flux(left,left+1,face_flux({left:1.},{left+1:1.},H,
                                      mface(left,left+1)))

    def ghost(c:int,f:list[int])->dict[int,float]:
        if method=='LIF':
            return {c:2/3,f[0]:1/3}
        if method=='QIF':
            return {c:8/15,f[0]:2/3,f[1]:-1/5}
        # The printed Eqs. 3.24-3.25 are not polynomial-exact for the
        # physical ghost position; Eq. 3.25 even prints 21/10, breaking
        # constant preservation. Use the independently derived cubic
        # Lagrange weights and report this deviation from the paper.
        return {c:16/35,f[0]:1.,f[1]:-3/5,f[2]:1/7}

    def zombie(f:list[int])->dict[int,float]:
        return {f[0]:5/16,f[1]:15/16,f[2]:-5/16,f[3]:1/16}

    left_c=m-1
    left_f=list(range(m,m+4))
    mleft=float(coefficient(.5,contrast,profile)[0])
    mright=float(coefficient(1.5,contrast,profile)[0])
    fine_flux=face_flux(ghost(left_c,left_f),{left_f[0]:1.},h,mleft)
    coarse_flux=(face_flux({left_c:1.},zombie(left_f),H,mleft)
                 if method=='CI' else None)
    add_flux(left_c,left_f[0],fine_flux,coarse_flux)

    right_f=list(range(m+n-1,m+n-5,-1))
    right_c=m+n
    fine_flux=face_flux({right_f[0]:1.},ghost(right_c,right_f),h,mright)
    if method=='CI':
        # The coarse cell is on the right, so its interface flux is
        # the left-to-right flux from the fine-side zombie to coarse.
        coarse_flux=face_flux(zombie(right_f),{right_c:1.},H,mright)
        for k,v in fine_flux.items():a[right_f[0],k]+=v/widths[right_f[0]]
        for k,v in coarse_flux.items():a[right_c,k]-=v/widths[right_c]
    else:
        add_flux(right_f[0],right_c,fine_flux)
    return a.tocsr(),x,widths


def run(n:int,method:str,contrast:float=1.,profile:str='constant'
        )->dict[str,float|int|str]:
    a,x,widths=matrix(n,method,contrast,profile)
    f=forcing(x,contrast,profile)
    u=spsolve(a,f)
    residual=np.max(np.abs(a@u-f))
    error=np.max(np.abs(u-exact(x)))
    mass=abs(np.dot(widths,u-f))
    const=np.max(np.abs(a@np.ones(len(x))-1))
    stiffness=a.copy();stiffness.setdiag(stiffness.diagonal()-1)
    off=stiffness.copy();off.setdiag(np.zeros(len(x)));off.eliminate_zeros()
    offpositive=float(max(0,off.data.max())) if off.nnz else 0.
    diag_margin=float(np.min(stiffness.diagonal()
                       -np.asarray(abs(off).sum(axis=1)).ravel()))
    weighted=stiffness.multiply(widths[:,None]).tocsr()
    asym=weighted-weighted.T
    weighted_asym=float(max(abs(asym.data))) if asym.nnz else 0.
    return {'method':method,'root_n':n,'dof':len(x),
            'contrast':contrast,'profile':profile,
            'Linf':error,'paper_Linf':PAPER[method][n],
            'relative_table_difference':error/PAPER[method][n]-1,
            'mass_balance':mass,'true_residual_Linf':residual,
            'constant_operator_error':const,
            'positive_offdiagonal_max':offpositive,
            'diagonal_dominance_margin_min':diag_margin,
            'weighted_asymmetry_max':weighted_asym}


def main()->None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[]
    for method in ('LIF','QIF','CI'):
        previous=None
        for n in (8,16,32,64,128,256,512):
            row=run(n,method)
            row['order']=np.log2(previous/row['Linf']) if previous else ''
            rows.append(row)
            previous=row['Linf']
            print(method,n,'Linf',f"{row['Linf']:.8e}",
                  'paper',f"{row['paper_Linf']:.8e}",
                  'mass',f"{row['mass_balance']:.3e}")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
