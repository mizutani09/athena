#!/usr/bin/env python3
"""Exact local face-closure benchmark for a positive linear radiation field.

Physical-boundary faces are excluded. E(x)=1+x-1/2, sigma=1/3, and all interior centered
gradients and cell averages are exact. This is a frozen constitutive test.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def closure(r):
    lam = (2.0 + r) / (6.0 + 3.0 * r + r * r)
    chi = lam + (lam * r) ** 2
    return lam, (3.0 - chi) / 2.0


rows = []
for n in (8, 16, 32, 64, 128):
    h = 1.0 / n
    sigma = 1.0 / 3.0
    cell = [1.0 + (i + 0.5) * h - 0.5 for i in range(n)]
    errors = {method: {q: [] for q in ('lambda', 'zeta', 'radiation_pressure')}
              for method in ('B', 'D')}
    for i in range(2, n - 1):
        xf = i * h
        ef = 1.0 + xf - 0.5
        exact_lambda, exact_zeta = closure(1.0 / (sigma * ef))
        left_lambda, left_zeta = closure(1.0 / (sigma * cell[i - 1]))
        right_lambda, right_zeta = closure(1.0 / (sigma * cell[i]))
        b_lambda = 0.5 * (left_lambda + right_lambda)
        b_zeta = 0.5 * (left_zeta + right_zeta)
        # DirectFaceClosure: centered E, centered sigma, two-point normal
        # derivative. The transverse derivatives are zero in this field.
        d_lambda, d_zeta = closure(
            ((cell[i] - cell[i - 1]) / h)
            / (sigma * 0.5 * (cell[i] + cell[i - 1])))
        for method, lam, zeta in (('B', b_lambda, b_zeta),
                                  ('D', d_lambda, d_zeta)):
            errors[method]['lambda'].append(abs(lam - exact_lambda))
            errors[method]['zeta'].append(abs(zeta - exact_zeta))
            errors[method]['radiation_pressure'].append(
                abs(lam * ef - exact_lambda * ef))
    for method, quantities in errors.items():
        for quantity, error in quantities.items():
            rows.append(dict(n=n, method=method, quantity=quantity,
                             faces=len(error), L1=sum(error) / len(error),
                             Linf=max(error)))

path = ROOT / 'linear_face_exact.csv'
with path.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
print(path)
