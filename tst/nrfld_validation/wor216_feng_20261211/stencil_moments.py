#!/usr/bin/env python3
"""Exact-rational ghost-stencil moment audit; no Athena++ code imported.

Coordinates are in units of the fine spacing h. This script audits the
printed Feng 1D formulas separately from geometrically derived variants.
It also checks Feng's 2D Delta formula against the current NR-FLD flux.
"""
from __future__ import annotations

import csv
from pathlib import Path

import sympy as sp


R=sp.Rational
H=R(1,2)


def moment(weights:dict[str,sp.Rational],points:dict[str,tuple],
           target:tuple,powers:tuple[int,...])->sp.Rational:
    return sp.expand(sum(w*sp.prod(point[d]**powers[d]
                                  for d in range(len(powers)))
                         for key,w in weights.items()
                         for point in [points[key]])
                     -sp.prod(target[d]**powers[d]
                             for d in range(len(powers))))


def average_monomial(center:tuple,width:sp.Rational,
                     powers:tuple[int,...])->sp.Rational:
    factors=[]
    for coordinate,power in zip(center,powers):
        if power==0:factors.append(R(1))
        elif power==1:factors.append(coordinate)
        elif power==2:factors.append(coordinate**2+width**2/12)
        else:raise ValueError(power)
    return sp.prod(factors)


def report(name:str,weights:dict[str,sp.Rational],
           points:dict[str,tuple],target:tuple,powers:list[tuple[int,...]])->list[dict]:
    rows=[]
    worst=sp.simplify(sum(w*(R(1,100) if w>=0 else R(1))
                          for w in weights.values()))
    for p in powers:
        rows.append({'stencil':name,'monomial':' '.join(map(str,p)),
                     'error':str(moment(weights,points,target,p)),
                     'coefficient_sum':str(sum(weights.values())),
                     'min_weight':str(min(weights.values())),
                     'max_weight':str(max(weights.values())),
                     'ghost_for_positive_inputs':str(worst)})
    return rows


def main()->None:
    points1={'C':(R(-1),),'F0':(H,),'F1':(R(3,2),),
             'F2':(R(5,2),)}
    target1=(R(-1,2),)
    one_d={
        'Feng LIF Eq3.19':{'C':R(2,3),'F0':R(1,3)},
        'Feng QIF Eq3.12':{'C':R(8,15),'F0':R(2,3),'F1':R(-1,5)},
        'Feng CI printed Eq3.24':{'C':R(-1,9),'F0':R(10,21),
                                   'F1':R(2,3),'F2':R(-2,63)},
        'Geometric cubic Lagrange':{'C':R(16,35),'F0':R(1),
                                     'F1':R(-3,5),'F2':R(1,7)},
    }
    rows=[]
    for name,weights in one_d.items():
        rows+=report(name,weights,points1,target1,[(i,) for i in range(4)])
    # Eq3.25, as printed in the PDF, has 21/10 instead of the left
    # Eq3.24's 10/21. This is recorded separately because even constants
    # then fail at the right interface.
    rows+=report('Feng CI printed Eq3.25',
                 {'C':R(-1,9),'F0':R(21,10),'F1':R(2,3),'F2':R(-2,63)},
                 points1,target1,[(i,) for i in range(4)])

    points2={'C':(R(-1),R(0)),'Fu':(H,H),'Fl':(H,-H)}
    target2=(R(-1,2),H)
    delta={'C':R(2,3),'Fu':R(2,3),'Fl':R(-1,3)}
    rows+=report('Feng LIF Delta Eq4.13',delta,points2,target2,
                 [(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)])

    # Figure 4(a), top: Lambda uses a diagonal quadratic through one
    # coarse center and two interior fine centers. The coordinates are
    # read from the rendered figure, not inferred from extracted text.
    lam_points={'C':(R(-1),R(0)),'F1':(H,R(3,2)),
                'F2':(R(3,2),R(5,2))}
    quad_powers=[(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)]
    rows+=report('Feng QIF Lambda Fig4(a)',
                 {'C':R(8,15),'F1':R(2,3),'F2':R(-1,5)},
                 lam_points,target2,quad_powers)

    # Figure 4(b), bottom: little-Pi uses a centered coarse tangent
    # slope, followed by the 1D linear normal interpolation.
    pi_points={'Cm':(R(-1),R(-2)),'C':(R(-1),R(0)),
               'Cp':(R(-1),R(2)),'F0':(H,H),'F1':(R(3,2),H)}
    rows+=report('Feng LIF little-Pi Fig4(b)',
                 {'Cm':R(-1,12),'C':R(2,3),
                  'Cp':R(1,12),'F0':R(1,3)},
                 pi_points,target2,quad_powers)

    # Figure 4(a), bottom: Pi uses quadratic coarse tangential
    # interpolation at y=h/2 and 1D QIF in the normal direction.
    rows+=report('Feng QIF Pi Fig4(a)',
                 {'Cm':R(-1,20),'C':R(1,2),'Cp':R(1,12),
                  'F0':R(2,3),'F1':R(-1,5)},
                 pi_points,target2,quad_powers)

    # The Athena++ current face formula for a single transverse direction:
    # F_eff = Fu - (Fu-Fl)/2 = (Fu+Fl)/2,
    # g = (F_eff-C)/(3h/2) = (Fu-G_Delta)/h.
    current=sp.expand((R(1,2)*sp.Symbol('Fu')+
                       R(1,2)*sp.Symbol('Fl')-sp.Symbol('C'))/R(3,2))
    feng=sp.expand(sp.Symbol('Fu')-
                   (R(2,3)*sp.Symbol('C')+R(2,3)*sp.Symbol('Fu')-
                    R(1,3)*sp.Symbol('Fl')))
    if sp.simplify(current-feng)!=0:
        raise AssertionError('current 2D flux differs from Feng LIF Delta')

    # Athena++ 3D extension uses two sibling offsets additively. It is
    # affine-exact but does not reproduce the mixed yz term in the ghost.
    points3={'C':(R(-1),R(0),R(0)),
             'F':(H,H,H),'Fy':(H,-H,H),'Fz':(H,H,-H)}
    target3=(R(-1,2),H,H)
    current3={'C':R(2,3),'F':R(1),
              'Fy':R(-1,3),'Fz':R(-1,3)}
    rows+=report('Athena current 3D additive Delta',current3,
                 points3,target3,[(0,0,0),(1,0,0),(0,1,0),(0,0,1),
                                  (0,1,1),(1,1,0),(1,0,1)])

    # A 3D tensor extension of the coarse tangential plane. This is a
    # derived cell-average construction, not an equation in Feng Section 7.
    coarse3={f'C{dy:+d}{dz:+d}':(R(-1),R(2*dy),R(2*dz))
             for dy in (-1,0,1) for dz in (-1,0,1)}
    coarse_weights={key:R(0) for key in coarse3}
    coarse_weights['C+0+0']=R(1)
    for axis in (-1,1):
        coarse_weights[f'C{axis:+d}+0']+=R(axis,8)
        coarse_weights[f'C+0{axis:+d}']+=R(axis,8)
    for dy in (-1,1):
        for dz in (-1,1):
            coarse_weights[f'C{dy:+d}{dz:+d}']+=R(dy*dz,64)
    points3ca={**coarse3,'F0':(H,H,H),'F1':(R(3,2),H,H)}
    weights3ca={key:R(1,2)*w for key,w in coarse_weights.items()}
    weights3ca.update({'F0':R(3,4),'F1':R(-1,4)})
    worst3ca=sum(w*(R(1,100) if w>=0 else R(1))
                 for w in weights3ca.values())
    quad3=[(0,0,0),(1,0,0),(0,1,0),(0,0,1),
           (2,0,0),(0,2,0),(0,0,2),(1,1,0),(1,0,1),(0,1,1)]
    for powers in quad3:
        value=sp.expand(sum(w*average_monomial(points3ca[key],
                                               R(2) if key.startswith('C') else R(1),
                                               powers)
                            for key,w in weights3ca.items())
                        -average_monomial(target3,R(1),powers))
        rows.append({'stencil':'Derived 3D cell-average QIF Pi',
                     'monomial':' '.join(map(str,powers)),
                     'error':str(value),
                     'coefficient_sum':str(sum(weights3ca.values())),
                     'min_weight':str(min(weights3ca.values())),
                     'max_weight':str(max(weights3ca.values())),
                     'ghost_for_positive_inputs':str(worst3ca)})
        if value!=0:
            raise AssertionError(('3D cell-average quadratic exactness',powers,value))

    out=Path(__file__).parent/'results'/'stencil_moments.csv'
    out.parent.mkdir(exist_ok=True)
    with out.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    for row in rows:
        if row['error']!='0':
            print(row['stencil'],row['monomial'],'error',row['error'])
    print('2D Athena current face gradient equals Feng LIF Delta exactly')


if __name__=='__main__':main()
