#!/usr/bin/env python3
"""Manufactured 1D variable-diffusivity robustness controls."""
import csv
from pathlib import Path

from feng_1d_helmholtz import run


def main():
    rows=[]
    for profile in ('smooth','interface_peak'):
        for contrast in (10.,100.):
            for n in (32,64,128,256):
                for method in ('LIF','QIF'):
                    row=run(n,method,contrast,profile)
                    rows.append(row)
                    print(profile,contrast,n,method,
                          f"Linf={row['Linf']:.4e}",
                          f"offdiag+={row['positive_offdiagonal_max']:.3e}",
                          f"margin={row['diagonal_dominance_margin_min']:.3e}")
    out=Path(__file__).parent/'results'/'variable_coefficient_1d.csv'
    with out.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
