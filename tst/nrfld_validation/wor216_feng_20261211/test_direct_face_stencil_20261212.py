#!/usr/bin/env python3
"""Exact-rational checks for the experimental 2C+2F face derivative."""
from fractions import Fraction as Q


def avg_power(n, left, right):
    return (right ** (n + 1) - left ** (n + 1)) / ((n + 1) * (right - left))


def face(c0, c1, f0, f1):
    return -Q(23, 30) * c0 + Q(1, 15) * c1 + Q(37, 60) * f0 + Q(1, 12) * f1


for degree in range(4):
    # Fine spacing h=1, coarse spacing H=2; interface at x=0.
    c0 = avg_power(degree, Q(-2), Q(0))
    c1 = avg_power(degree, Q(-4), Q(-2))
    f0 = avg_power(degree, Q(0), Q(1))
    f1 = avg_power(degree, Q(1), Q(2))
    direct = face(c0, c1, f0, f1)
    exact = Q(1) if degree == 1 else Q(0)
    assert direct == exact, (degree, direct, exact)
    ghost = Q(23, 30)*c0-Q(1, 15)*c1+Q(23, 60)*f0-Q(1, 12)*f1
    assert f0-ghost == direct
    coarse_face = Q(37, 46)*f0+Q(5, 46)*f1+Q(2, 23)*c1
    coarse_flux = Q(23, 15)*(coarse_face-c0)/2
    assert coarse_flux == direct
print('2C+2F face derivative: degree 0–3 exact; fine/coarse flux identical')
