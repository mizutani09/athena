#!/usr/bin/env python3
"""Exact fixed-lambda radiation work under prescribed material compression."""
import csv
from pathlib import Path

lam = 1.0 / 3.0
out = Path(__file__).with_name('material_compression_exact.csv')
with out.open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['density_ratio', 'exact_Er_over_Er0', 'B_candidate',
                     'B_with_positive_fallback', 'C_candidate',
                     'B_fallback', 'B_relative_error', 'C_relative_error'])
    for r in [0.1, 0.2, 0.25, 0.5, 0.75, 1.0, 1.25, 2.0, 5.0, 10.0]:
        # D_t ln(E_r) = -(1+lambda) div(u),
        # D_t ln(rho) = -div(u): the exact finite change is r^(1+lambda).
        exact = r ** (1 + lam)
        b = 1 + (1 + lam) * (r - 1)
        fallback = b <= 0
        b_guarded = 1.0 if fallback else b
        c = exact
        writer.writerow([r, exact, b, b_guarded, c, int(fallback),
                         (b_guarded-exact)/exact, (c-exact)/exact])
