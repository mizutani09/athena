#!/usr/bin/env python3
"""Local analytic high-R FLD face oracle; this is not an Athena++ run.

At the initial Fourier state of the archived high-R test, insert exact cell
averages into candidate coarse/fine ghost stencils.  Compare the resulting
normal face flux with a Gauss-integrated continuum LP-FLD flux.  Separate
normal-gradient error from an optimistic centered-cell limiter estimate.
The latter uses *exact* ghost averages, not Athena++'s actual ghost fill,
and must not be interpreted as its lagged face coefficient.
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

K = 2*np.pi*np.array([1., 1/1.75, 1/1.75])
AMP = 0.5
SIGMA = 0.0004*4e10*1e-7  # rho=1, code-unit sigma_R=1.6


def lp(r):
    return (2+r)/(6+3*r+r*r)


def field(x, y, z, width):
    sinc = np.prod(np.sinc(K*width/(2*np.pi)))
    return 1+AMP*sinc*np.cos(K[0]*x+K[1]*y+K[2]*z)


def weights(source_centers, source_width, target_center, target_width):
    """Exact cell-average reproduction for {1,x,x²}."""
    x=np.asarray(source_centers)
    matrix=np.stack((np.ones(len(x)), x, x*x+source_width**2/12))
    target=np.array([1.,target_center,
                     target_center**2+target_width**2/12])
    return np.linalg.solve(matrix,target)


def run(n, face=.25):
    H=1/n; h=H/2
    axis=(np.arange(round(1.75/h))+.5)*h
    yy,zz=np.meshgrid(axis,axis)
    yc=(np.floor(yy/H)+.5)*H
    zc=(np.floor(zz/H)+.5)*H
    sy=np.where(yy>yc,1.,-1.)
    sz=np.where(zz>zc,1.,-1.)
    def f(x,dy=0.,dz=0.):return field(x,yy+dy,zz+dz,h)
    def c(x,dy=0.,dz=0.):return field(x,yc+dy,zc+dz,H)
    f0=f(face+h/2); f1=f(face+3*h/2)
    c0=c(face-H/2)
    # Existing additive fine-sibling tangent and coarse tensor tangent.
    fy=f(face+h/2,-sy*h,0.)
    fz=f(face+h/2,0.,-sz*h)
    ct=c0+sy*(c(face-H/2,H,0.)-c(face-H/2,-H,0.))/8 \
         +sz*(c(face-H/2,0.,H)-c(face-H/2,0.,-H))/8 \
         +sy*sz*(c(face-H/2,H,H)-c(face-H/2,H,-H)
                 -c(face-H/2,-H,H)+c(face-H/2,-H,-H))/64
    wy={-1:1/32-sy/8,0:np.full_like(sy,15/16),1:1/32+sy/8}
    wz={-1:1/32-sz/8,0:np.full_like(sz,15/16),1:1/32+sz/8}
    cq=sum(wy[i]*wz[j]*c(face-H/2,i*H,j*H)
           for i in (-1,0,1) for j in (-1,0,1))
    g={
       'current_LIF_Delta':2*c0/3+f0-(fy+fz)/3,
       'littlePi_coarse_tangent':2*ct/3+f0/3,
       'QIF_Pi_point':8*cq/15+2*f0/3-f1/5,
       'QIF_Pi_cell_average':ct/2+3*f0/4-f1/4,
       'QIF_Lambda_point':8*c0/15+2*f(face+h/2,sy*h,sz*h)/3
                          -f(face+3*h/2,2*sy*h,2*sz*h)/5,
    }
    # Zhang (2011)-style coarse-only tensor quadratic cell-average
    # interpolation, then a centered fine ghost/fine cell gradient.
    # This needs 3 coarse normal layers: an independent stencil candidate.
    wx=weights([face-H/2,face-3*H/2,face-5*H/2],H,face-h/2,h)
    wy2={s:weights([-H,0,H],H,s*H/4,h) for s in (-1,1)}
    g_coarse=np.zeros_like(f0)
    ct_p2=np.zeros_like(f0)
    for ix,xx in enumerate((face-H/2,face-3*H/2,face-5*H/2)):
      for iy,dy in enumerate((-H,0,H)):
       for iz,dz in enumerate((-H,0,H)):
        coeff=wx[ix]*np.where(sy>0,wy2[1][iy],wy2[-1][iy]) \
                    *np.where(sz>0,wy2[1][iz],wy2[-1][iz])
        g_coarse+=coeff*c(xx,dy,dz)
        if ix==0:
          ct_p2+=np.where(sy>0,wy2[1][iy],wy2[-1][iy]) \
               *np.where(sz>0,wy2[1][iz],wy2[-1][iz])*c(xx,dy,dz)
    g['Zhang_p2_coarse_only']=g_coarse
    g['cellavgPi_tensor_p2_tangent']=ct_p2/2+3*f0/4-f1/4
    x1=face-3*H/2
    c1=c(x1)+sy*(c(x1,H,0.)-c(x1,-H,0.))/8 \
       +sz*(c(x1,0.,H)-c(x1,0.,-H))/8 \
       +sy*sz*(c(x1,H,H)-c(x1,H,-H)
               -c(x1,-H,H)+c(x1,-H,-H))/64
    g['cubic_2coarse_2fine']=7*ct/10-c1/20+19*f0/40-f1/8
    # Exact subface-averaged continuum FLD flux by 4x4 Gauss quadrature.
    nodes,w=np.polynomial.legendre.leggauss(4)
    f_ref=np.zeros_like(f0)
    for a,wa in zip(nodes,w):
      for b,wb in zip(nodes,w):
        phase=K[0]*face+K[1]*(yy+a*h/2)+K[2]*(zz+b*h/2)
        E=1+AMP*np.cos(phase)
        gradmag=AMP*np.linalg.norm(K)*np.abs(np.sin(phase))
        r=gradmag/(SIGMA*E)
        f_ref+=wa*wb*lp(r)*AMP*K[0]*np.sin(phase)/SIGMA/4
    # At the exact face center: separate gradient stencil and coefficient.
    phase=K[0]*face+K[1]*yy+K[2]*zz
    Eface=1+AMP*np.cos(phase)
    grad=AMP*np.linalg.norm(K)*np.abs(np.sin(phase))
    d_exact=lp(grad/(SIGMA*Eface))/SIGMA
    # Optimistic centered gradient from exact ghost averages.  Actual code
    # may fill this ghost differently, so this is only a sensitivity bound.
    ge=f(face-h/2)
    gx=(f0-ge)/h
    gy=(f(face+h/2,h)-f(face+h/2,-h)
       +f(face-h/2,h)-f(face-h/2,-h))/(4*h)
    gz=(f(face+h/2,0,h)-f(face+h/2,0,-h)
       +f(face-h/2,0,h)-f(face-h/2,0,-h))/(4*h)
    de=lp(np.sqrt(gx*gx+gy*gy+gz*gz)/(SIGMA*((f0+ge)/2)))/SIGMA
    rows=[]
    for name,ghost in g.items():
      gradient=(f0-ghost)/h
      for closure,d in [('exact_center',d_exact),('centered_cells',de)]:
        flux=-d*gradient
        error=flux-f_ref
        rows.append(dict(root_n=n,method=name,closure=closure,
             mean_abs_flux_error=float(np.mean(np.abs(error))),
             rms_flux_error=float(np.sqrt(np.mean(error*error))),
             max_abs_flux_error=float(np.max(np.abs(error))),
             mean_abs_gradient_error=float(np.mean(np.abs(gradient-
                 (-AMP*K[0]*np.sin(phase))))),
             mean_abs_D_error=float(np.mean(np.abs(d-d_exact))),
             reference_mean_abs_flux=float(np.mean(np.abs(f_ref))),
             min_ghost=float(np.min(ghost))))
    # A direct cubic face derivative (not a ghost stencil) uses the same
    # two coarse and two fine cell averages.  It is evaluated as another
    # candidate; Athena++ does not currently implement this operator.
    cubic_gradient=(-23*ct/30+c1/15+37*f0/60+f1/12)/h
    for closure,d in [('exact_center',d_exact),('centered_cells',de)]:
      flux=-d*cubic_gradient
      error=flux-f_ref
      rows.append(dict(root_n=n,method='cubic_direct_face_flux',closure=closure,
         mean_abs_flux_error=float(np.mean(np.abs(error))),
         rms_flux_error=float(np.sqrt(np.mean(error*error))),
         max_abs_flux_error=float(np.max(np.abs(error))),
         mean_abs_gradient_error=float(np.mean(np.abs(cubic_gradient-
             (-AMP*K[0]*np.sin(phase))))),
         mean_abs_D_error=float(np.mean(np.abs(d-d_exact))),
         reference_mean_abs_flux=float(np.mean(np.abs(f_ref))),
         min_ghost=float('nan')))
    return rows


if __name__=='__main__':
    out=Path(__file__).parent/'results'/'highR_face_oracle_20261212.csv'
    rows=[v for n in (32,64,128) for v in run(n)]
    with out.open('w',newline='') as stream:
      writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
      writer.writeheader();writer.writerows(rows)
    for row in rows:
      if row['root_n']==32:
        print(row['method'],row['closure'],row['mean_abs_flux_error'])
