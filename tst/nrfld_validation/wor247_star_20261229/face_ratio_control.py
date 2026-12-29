#!/usr/bin/env python3
"""Reconstruct the initial tuned-contact HLLC face and isolate C3's r change."""
import csv
import math

from run_fixed import closure, HERE
from run_variable import load


def face_state(q, lam, alpha, mode):
    left, right = q
    gamma = 5./3.
    b = (1+lam) if mode == 'C2' else alpha
    cl = math.sqrt((gamma*left[1]+lam*b*left[5])/left[0])
    cr = math.sqrt((gamma*right[1]+lam*b*right[5])/right[0])
    rhoa = .5*(left[0]+right[0])
    ca = .5*(cl+cr)
    ptl, ptr = left[1]+lam*left[5], right[1]+lam*right[5]
    pmid = .5*(ptl+ptr+(left[2]-right[2])*rhoa*ca)
    ql = 1. if pmid<=ptl else math.sqrt(1+(gamma+1)/(2*gamma)*(pmid/ptl-1))
    qr = 1. if pmid<=ptr else math.sqrt(1+(gamma+1)/(2*gamma)*(pmid/ptr-1))
    al = left[2]-cl*ql
    ar = right[2]+cr*qr
    ml = left[0]*(left[2]-al)
    mr = -right[0]*(right[2]-ar)
    tl = ptl+(left[2]-al)*left[0]*left[2]
    tr = ptr+(right[2]-ar)*right[0]*right[2]
    am = (tl-tr)/(ml+mr)
    chosen_left = am>=0
    outer, velocity = (al,left[2]) if chosen_left else (ar,right[2])
    ratio = (outer-velocity)/(outer-am)
    return dict(mode=mode, cl=cl, cr=cr, outer_left=al, outer_right=ar,
                contact_speed=am, chosen_side='left' if chosen_left else 'right',
                density_ratio=ratio, star_factor=ratio**alpha)


def main():
    rows = []
    for n in (128, 256, 512):
        folder = HERE / 'raw' / f'contact_transition_N{n}_C1'
        x, q, t = load(sorted(folder.glob('*.prim_x_slice.*.athdf'))[0])
        assert t == 0 and x[n//2-1] < .5 < x[n//2]
        h = x[1]-x[0]
        sigma = .1*100
        i = n//2
        r_left = abs(q[5,i]-q[5,i-2])/(2*h*sigma*q[5,i-1])
        r_right = abs(q[5,i+1]-q[5,i-1])/(2*h*sigma*q[5,i])
        lam_left, alpha_left = closure(r_left)
        lam_right, alpha_right = closure(r_right)
        # The x=.5 contact lies on a 4-cell MeshBlock boundary. The source
        # averages each closure component from its adjacent cell centers.
        lam = .5*(lam_left+lam_right)
        alpha = .5*(alpha_left+alpha_right)
        for mode in ('C2','C3'):
            row = dict(n=n, R_left=r_left, R_right=r_right,
                lambda_face=lam, alpha_face=alpha)
            row.update(face_state((q[:,i-1],q[:,i]),lam,alpha,mode))
            rows.append(row)
    with (HERE / 'face_ratio_control.csv').open('w',newline='') as output:
        writer=csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    for n in (128,256,512):
        a,b=(row for row in rows if row['n']==n)
        print(n,'r C2/C3',a['density_ratio'],b['density_ratio'],
              'delta',b['density_ratio']-a['density_ratio'])


if __name__ == '__main__':
    main()
