#!/usr/bin/env python3
"""Independent local face oracle for four 3D extensions of Feng Fig. 4.

These are *derived candidate extensions*, not formulas stated in Feng's
Section 7. Shared coarse flux is defined as the sum of fine subface fluxes.
The test inserts exact cell averages into each ghost formula and compares
the numerical subface flux with the analytic Fourier face-average flux.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np


D=0.06245676208333333
K=np.array([2*math.pi,2*math.pi/1.75,2*math.pi/1.75])
DT=0.00025
AMP=0.05/(1+D*float(K@K)*DT)**12


def field(x:float,y:np.ndarray,z:np.ndarray,width:float,
          *,cell_average:bool)->np.ndarray:
    factor=float(np.prod(np.sinc(K*width/(2*math.pi)))) if cell_average else 1.
    return 1+AMP*factor*np.cos(K[0]*x+K[1]*y+K[2]*z)


def run(n:int,cell_average:bool)->list[dict]:
    H=1/n; h=H/2; face=.25
    ny=int(round(1.75/h))
    y=(np.arange(ny)+.5)*h
    z=(np.arange(ny)+.5)*h
    yy,zz=np.meshgrid(y,z)
    yc=(np.floor(yy/H)+.5)*H
    zc=(np.floor(zz/H)+.5)*H
    sy=np.sign(yy-yc)
    sz=np.sign(zz-zc)
    assert np.all(np.abs(sy)==1) and np.all(np.abs(sz)==1)

    def fine(x:float,dy:np.ndarray=0.,dz:np.ndarray=0.)->np.ndarray:
        return field(x,yy+dy,zz+dz,h,cell_average=cell_average)

    def coarse(dy:np.ndarray=0.,dz:np.ndarray=0.)->np.ndarray:
        return field(face-H/2,yc+dy,zc+dz,H,cell_average=cell_average)

    f0=fine(face+h/2)
    f1=fine(face+3*h/2)
    c0=coarse()
    fy=fine(face+h/2,-sy*h,0.)
    fz=fine(face+h/2,0.,-sz*h)
    # An additive 3D extension of Feng LIF Delta; this equals the
    # unlimited current NR-FLD tangential reconstruction.
    ghosts={'LIF_Delta_additive':2/3*c0+f0-(fy+fz)/3}

    # Little-Pi: coarse-center transverse slopes, with a symmetric
    # mixed term to avoid privileging y or z (an explicit 3D choice).
    cinterp=c0+sy*(coarse(H,0.)-coarse(-H,0.))/8 \
              +sz*(coarse(0.,H)-coarse(0.,-H))/8 \
              +sy*sz*(coarse(H,H)-coarse(H,-H)
                      -coarse(-H,H)+coarse(-H,-H))/64
    ghosts['LIF_littlePi_tensor']=2/3*cinterp+f0/3

    # A separately derived cell-average QIF normal formula. For a
    # quadratic represented by one coarse (width 2h) and two fine
    # (width h) *cell averages*, the ghost average is
    # 1/2 C + 3/4 F0 - 1/4 F1, not Feng's point-value weights.
    ghosts['QIF_Pi_cellavg_adapted']=.5*cinterp+.75*f0-.25*f1

    # QIF Pi: tensor quadratic interpolation of the coarse-side
    # tangential plane, followed by Feng's 1D QIF normal formula.
    wy={-1:1/32-sy/8,0:np.full_like(sy,15/16),
        1:1/32+sy/8}
    wz={-1:1/32-sz/8,0:np.full_like(sz,15/16),
        1:1/32+sz/8}
    cq=sum(wy[i]*wz[j]*coarse(i*H,j*H)
           for i in (-1,0,1) for j in (-1,0,1))
    ghosts['QIF_Pi_tensor']=8/15*cq+2/3*f0-1/5*f1

    # QIF Lambda: the diagonal through C, ghost and two interior
    # fine centers; use the original 1D quadratic coefficients.
    fl1=fine(face+h/2,sy*h,sz*h)
    fl2=fine(face+3*h/2,2*sy*h,2*sz*h)
    ghosts['QIF_Lambda_diagonal']=8/15*c0+2/3*fl1-1/5*fl2
    ghosts['QIF_Lambda_cellavg_trial']=.5*c0+.75*fl1-.25*fl2

    physical=D*AMP*K[0]*np.sin(K[0]*face+K[1]*yy+K[2]*zz)
    if cell_average:
        physical*=np.sinc(K[1]*h/(2*math.pi))*np.sinc(K[2]*h/(2*math.pi))
    exact_ghost=field(face-h/2,yy,zz,h,cell_average=cell_average)
    rows=[]
    for name,g in ghosts.items():
        flux=-D*(f0-g)/h
        rows.append({'root_n':n,'variant':name,
                     'values':'cell_average' if cell_average else 'point',
                     'mean_abs_ghost_error':float(np.mean(np.abs(g-exact_ghost))),
                     'mean_abs_flux_error':float(np.mean(np.abs(flux-physical))),
                     'rms_flux_error':float(np.sqrt(np.mean((flux-physical)**2))),
                     'max_abs_flux_error':float(np.max(np.abs(flux-physical))),
                     'min_ghost':float(np.min(g)),
                     'max_ghost':float(np.max(g)),
                     'reference_flux_scale':float(D*AMP*np.linalg.norm(K))})
    return rows


def main()->None:
    rows=[r for n in (32,64,128) for average in (False,True)
          for r in run(n,average)]
    out=Path(__file__).parent/'results'/'face_oracle_3d.csv'
    out.parent.mkdir(exist_ok=True)
    with out.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    for row in rows:
        if row['values']=='cell_average':
            print(row['root_n'],row['variant'],
                  f"mean|dF|={row['mean_abs_flux_error']:.6e}")


if __name__=='__main__':main()
