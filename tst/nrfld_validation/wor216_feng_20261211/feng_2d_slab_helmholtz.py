#!/usr/bin/env python3
"""Independent periodic 2D composite-grid Helmholtz solver on an x-SMR slab.

The four Fig. 4 stencils are applied to an interface without corners. This
is a controlled comparison, *not* a reproduction of Feng's box-in-box
Tables 2-3. Every fine subface flux enters both adjacent cells once.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


METHODS=('LIF_Delta','LIF_littlePi','LIF_convex_coarse','QIF_Lambda','QIF_Pi',
         'QIF_Pi_cellavg_adapted','QI_Lambda_nonconservative')
LY=1.75
KX=2*np.pi
KY=2*np.pi/LY
AMP=.05
BETA=1.
D=1.


def diffusivity(x:float|np.ndarray,contrast:float)->tuple[np.ndarray,np.ndarray]:
    x=np.asarray(x)
    if contrast==1.:
        return np.ones_like(x),np.zeros_like(x)
    power=np.log(contrast)*np.sin(2*np.pi*x)**2
    d=np.exp(power)
    return d,d*np.log(contrast)*2*np.pi*np.sin(4*np.pi*x)


def solve(n:int,method:str,formulation:str,contrast:float=1.,
          field_csv:Path|None=None)->dict:
    if n<16 or n%4 or method not in METHODS:
        raise ValueError((n,method))
    if formulation not in ('point','cell_average'):
        raise ValueError(formulation)
    if contrast!=1. and formulation!='point':
        raise ValueError('variable-coefficient cell-average RHS not implemented')
    H=1/n; h=H/2; ny0=round(LY*n); ny1=2*ny0
    if ny0!=LY*n:raise ValueError('lateral extent must fit whole coarse cells')
    left_n=n//4; fine_n=n; right_n=n//4
    nc=(left_n+right_n)*ny0
    count=nc+fine_n*ny1

    def c(i:int,j:int)->int:
        if i<left_n:return i*ny0+j%ny0
        if i>=3*n//4:return (left_n+i-3*n//4)*ny0+j%ny0
        raise ValueError('covered coarse cell')

    def f(i:int,j:int)->int:return nc+i*ny1+j%ny1

    x=np.empty(count);y=np.empty(count);width=np.empty(count)
    for i in list(range(left_n))+list(range(3*n//4,n)):
        for j in range(ny0):
            q=c(i,j);x[q]=(i+.5)*H;y[q]=(j+.5)*H;width[q]=H
    for i in range(fine_n):
        for j in range(ny1):
            q=f(i,j);x[q]=.25+(i+.5)*h;y[q]=(j+.5)*h;width[q]=h
    volume=width**2
    I=[];J=[];V=[]

    def flux(a:dict[int,float],b:dict[int,float],spacing:float,
             face_x:float)->dict[int,float]:
        out:dict[int,float]={}
        coefficient=float(diffusivity(face_x,contrast)[0])
        for q,w in a.items():out[q]=out.get(q,0.)+coefficient*w/spacing
        for q,w in b.items():out[q]=out.get(q,0.)-coefficient*w/spacing
        return out

    def add_face(left:int,right:int,coeff:dict[int,float],area:float)->None:
        for q,w in coeff.items():
            I.extend((left,right));J.extend((q,q))
            V.extend((area*w/volume[left],-area*w/volume[right]))

    def add_biflux(left:int,right:int,left_coeff:dict[int,float],
                   right_coeff:dict[int,float],area:float)->None:
        """Deliberately nonconservative control: distinct face fluxes."""
        for q,w in left_coeff.items():
            I.append(left);J.append(q);V.append(area*w/volume[left])
        for q,w in right_coeff.items():
            I.append(right);J.append(q);V.append(-area*w/volume[right])

    for q in range(count):I.append(q);J.append(q);V.append(BETA)
    for i in list(range(left_n))+list(range(3*n//4,n)):
        for j in range(ny0):
            left=c(i,j)
            # Right coarse neighbor, including the periodic outer seam.
            if i<left_n-1 or 3*n//4<=i<n-1:
                right=c(i+1,j)
                add_face(left,right,flux({left:1.},{right:1.},H,
                                         (i+1)*H),H)
            elif i==n-1:
                right=c(0,j)
                add_face(left,right,flux({left:1.},{right:1.},H,1.),H)
            right=c(i,j+1)
            add_face(left,right,flux({left:1.},{right:1.},H,(i+.5)*H),H)
    for i in range(fine_n):
        for j in range(ny1):
            left=f(i,j)
            if i<fine_n-1:
                right=f(i+1,j)
                add_face(left,right,flux({left:1.},{right:1.},h,
                                         .25+(i+1)*h),h)
            right=f(i,j+1)
            add_face(left,right,flux({left:1.},{right:1.},h,
                                     .25+(i+.5)*h),h)

    def ghost(coarse_i:int,fine_i:int,fine_next_i:int,jf:int)->dict[int,float]:
        jc=jf//2; s=1 if jf%2 else -1
        C=c(coarse_i,jc);F=f(fine_i,jf)
        if method=='LIF_Delta':
            return {C:2/3,F:2/3,f(fine_i,jf^1):-1/3}
        if method=='LIF_littlePi':
            return {C:2/3,c(coarse_i,jc+1):s/12,
                    c(coarse_i,jc-1):-s/12,F:1/3}
        if method=='LIF_convex_coarse':
            return {C:1/2,c(coarse_i,jc+s):1/6,F:1/3}
        if method in ('QIF_Lambda','QI_Lambda_nonconservative'):
            return {C:8/15,f(fine_i,jf+s):2/3,
                    f(fine_next_i,jf+s*2):-1/5}
        F1=f(fine_next_i,jf)
        if method=='QIF_Pi':
            return {c(coarse_i,jc-1):(1/32-s/8)*8/15,
                    C:1/2,c(coarse_i,jc+1):(1/32+s/8)*8/15,
                    F:2/3,F1:-1/5}
        # Cell-average-adjusted normal QIF with coarse transverse
        # interpolation. It is a derived trial, not Feng's point stencil.
        return {C:1/2,c(coarse_i,jc+1):s/16,
                c(coarse_i,jc-1):-s/16,F:3/4,F1:-1/4}

    def zombie(fine_i:int,fine_next_i:int,jf:int)->dict[int,float]:
        """Bilinear point / conservative four-fine-cell coarse-center value."""
        first=2*(jf//2)
        return {f(i,j):1/4 for i in (fine_i,fine_next_i)
                for j in (first,first+1)}

    for j in range(ny1):
        left=c(left_n-1,j//2);right=f(0,j)
        fine_coeff=flux(ghost(left_n-1,0,1,j),{right:1.},h,.25)
        if method=='QI_Lambda_nonconservative':
            coarse_coeff=flux({left:1.},zombie(0,1,j),H,.25)
            add_biflux(left,right,coarse_coeff,fine_coeff,h)
        else:
            add_face(left,right,fine_coeff,h)
        left=f(fine_n-1,j);right=c(3*n//4,j//2)
        fine_coeff=flux({left:1.},ghost(3*n//4,fine_n-1,
                                         fine_n-2,j),h,.75)
        if method=='QI_Lambda_nonconservative':
            coarse_coeff=flux(zombie(fine_n-1,fine_n-2,j),{right:1.},H,.75)
            add_biflux(left,right,fine_coeff,coarse_coeff,h)
        else:
            add_face(left,right,fine_coeff,h)

    a=coo_matrix((V,(I,J)),shape=(count,count)).tocsr()
    phase=KX*x+KY*y
    factor=(np.sinc(KX*width/(2*np.pi))*np.sinc(KY*width/(2*np.pi))
            if formulation=='cell_average' else np.ones(count))
    exact=1+AMP*factor*np.cos(phase)
    coeff,derivative=diffusivity(x,contrast)
    rhs=BETA+AMP*factor*((BETA+coeff*(KX**2+KY**2))*np.cos(phase)
                           +derivative*KX*np.sin(phase))
    start=time.perf_counter()
    u=spsolve(a,rhs)
    wall=time.perf_counter()-start
    error=u-exact
    if field_csv is not None:
        field_csv.parent.mkdir(parents=True,exist_ok=True)
        with field_csv.open('w',newline='') as stream:
            writer=csv.writer(stream,lineterminator='\n')
            writer.writerow(('x','y','width','region','numerical','reference',
                             'signed_error','volume'))
            for q in range(count):
                writer.writerow((x[q],y[q],width[q],
                                 'fine' if q>=nc else 'coarse',
                                 u[q],exact[q],error[q],volume[q]))
    mass=abs(np.dot(volume,BETA*u-rhs))/sum(volume)
    mismatch_abs=0.;mismatch_signed=0.;mismatch_max=0.
    if method=='QI_Lambda_nonconservative':
        def value(coeff:dict[int,float])->float:
            return sum(weight*u[q] for q,weight in coeff.items())
        for j in range(ny1):
            C=c(left_n-1,j//2);F=f(0,j)
            fg=value(flux(ghost(left_n-1,0,1,j),{F:1.},h,.25))
            cg=value(flux({C:1.},zombie(0,1,j),H,.25))
            difference=cg-fg
            mismatch_abs+=h*abs(difference)
            mismatch_signed+=h*difference
            mismatch_max=max(mismatch_max,abs(difference))
            F=f(fine_n-1,j);C=c(3*n//4,j//2)
            fg=value(flux({F:1.},ghost(3*n//4,fine_n-1,fine_n-2,j),h,.75))
            cg=value(flux(zombie(fine_n-1,fine_n-2,j),{C:1.},H,.75))
            difference=cg-fg
            mismatch_abs+=h*abs(difference)
            mismatch_signed+=h*difference
            mismatch_max=max(mismatch_max,abs(difference))
    diffusion=a.copy();diffusion.setdiag(diffusion.diagonal()-BETA)
    off=diffusion.copy();off.setdiag(np.zeros(count));off.eliminate_zeros()
    asym=diffusion.multiply(volume[:,None]).tocsr()
    asym=(asym-asym.T).tocsr()
    return {'root_n':n,'method':method,'formulation':formulation,
            'diffusivity_contrast':contrast,
            'dof':count,'L1':float(np.dot(volume,abs(error))/sum(volume)),
            'L2':float(np.sqrt(np.dot(volume,error**2)/sum(volume))),
            'Linf':float(max(abs(error))),
            'mass_residual':float(mass),'min_u':float(min(u)),
            'interface_mean_abs_flux_mismatch':mismatch_abs/(2*LY),
            'interface_signed_flux_mismatch':mismatch_signed,
            'interface_max_abs_flux_mismatch':mismatch_max,
            'max_true_residual':float(max(abs(a@u-rhs))),
            'constant_operator_error':float(max(abs(a@np.ones(count)-BETA))),
            'positive_offdiagonal_max':float(max(0.,max(off.data))) if off.nnz else 0.,
            'diagonal_dominance_margin_min':float(min(diffusion.diagonal()
                -np.asarray(abs(off).sum(axis=1)).ravel())),
            'volume_weighted_asymmetry_max':float(max(abs(asym.data))) if asym.nnz else 0.,
            'matrix_nnz':a.nnz,'solve_seconds':wall}


def solve_uniform(n:int,formulation:str,contrast:float=1.)->dict:
    """Periodic Cartesian control with N cells across x and LY*N across y."""
    ny=round(LY*n)
    if ny!=LY*n:raise ValueError(n)
    if contrast!=1. and formulation!='point':
        raise ValueError('variable-coefficient cell-average RHS not implemented')
    h=1/n
    count=n*ny
    xx=(np.arange(n)+.5)*h
    yy=(np.arange(ny)+.5)*h
    x,y=np.meshgrid(xx,yy,indexing='ij')
    phase=KX*x+KY*y
    factor=(np.sinc(KX*h/(2*np.pi))*np.sinc(KY*h/(2*np.pi))
            if formulation=='cell_average' else 1.)
    exact=(1+AMP*factor*np.cos(phase)).ravel()
    coeff,derivative=diffusivity(x,contrast)
    rhs=(BETA+AMP*factor*((BETA+coeff*(KX**2+KY**2))*np.cos(phase)
                            +derivative*KX*np.sin(phase))).ravel()
    # Four periodic nearest-neighbour entries per row, with the same
    # finite-volume face flux convention as the composite operator.
    ids=np.arange(count).reshape((n,ny))
    rows=[];cols=[];vals=[]
    diagonal=np.full((n,ny),BETA)
    for shift,axis in ((1,0),(-1,0),(1,1),(-1,1)):
        face_x=(x+(h/2 if shift==-1 else -h/2)
                if axis==0 else x)
        face_coefficient=diffusivity(face_x,contrast)[0]/h**2
        diagonal+=face_coefficient
        rows.append(ids.ravel())
        cols.append(np.roll(ids,shift,axis=axis).ravel())
        vals.append(-face_coefficient.ravel())
    rows.append(ids.ravel());cols.append(ids.ravel());vals.append(diagonal.ravel())
    a=coo_matrix((np.concatenate(vals),(np.concatenate(rows),
                 np.concatenate(cols))),shape=(count,count)).tocsr()
    start=time.perf_counter();u=spsolve(a,rhs);wall=time.perf_counter()-start
    error=u-exact
    diffusion=a.copy();diffusion.setdiag(diffusion.diagonal()-BETA)
    off=diffusion.copy();off.setdiag(np.zeros(count));off.eliminate_zeros()
    return {'root_n':n,'method':'Uniform','formulation':formulation,
            'diffusivity_contrast':contrast,
            'dof':count,'L1':float(np.mean(abs(error))),
            'L2':float(np.sqrt(np.mean(error**2))),
            'Linf':float(max(abs(error))),
            'mass_residual':float(abs(np.mean(BETA*u-rhs))),
            'min_u':float(min(u)),
            'interface_mean_abs_flux_mismatch':0.,
            'interface_signed_flux_mismatch':0.,
            'interface_max_abs_flux_mismatch':0.,
            'max_true_residual':float(max(abs(a@u-rhs))),
            'constant_operator_error':float(max(abs(a@np.ones(count)-BETA))),
            'positive_offdiagonal_max':0.,
            'diagonal_dominance_margin_min':float(min(diffusion.diagonal()
                -np.asarray(abs(off).sum(axis=1)).ravel())),
            'volume_weighted_asymmetry_max':0.,
            'matrix_nnz':a.nnz,'solve_seconds':wall}


def main()->None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--resolutions',nargs='+',type=int,default=[16,32,64])
    parser.add_argument('--formulations',nargs='+',default=['point','cell_average'])
    parser.add_argument('--contrast',type=float,default=1.)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[]
    for formulation in args.formulations:
        for n in args.resolutions:
            for resolution in (n,2*n):
                row=solve_uniform(resolution,formulation,args.contrast)
                row['root_n']=n
                row['method']=f'Uniform_N{resolution}'
                rows.append(row)
                print(formulation,n,row['method'],'L1',f"{row['L1']:.6e}",flush=True)
            for method in METHODS:
                row=solve(n,method,formulation,args.contrast)
                rows.append(row)
                print(formulation,n,method,'L1',f"{row['L1']:.6e}",
                      'mass',f"{row['mass_residual']:.2e}",
                      's',f"{row['solve_seconds']:.2f}",flush=True)
    args.output.parent.mkdir(exist_ok=True)
    with args.output.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
