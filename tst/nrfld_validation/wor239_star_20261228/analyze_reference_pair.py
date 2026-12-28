#!/usr/bin/env python3
"""Extract local pressure and radiation differences from XD conserved profiles."""
import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ordinary', type=Path, required=True)
    parser.add_argument('--contrast', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for case, path in [('ordinary', args.ordinary), ('rho_ratio_1000', args.contrast)]:
        with np.load(path) as data:
            ns = sorted(int(key.split('_')[0][1:]) for key in data.files
                        if key.endswith('_B'))
            for n in ns:
                b, c = (data[f'n{n}_{mode}'] for mode in 'BC')
                pb = (b[2]-.5*b[1]**2/b[0])*(2./3.)
                pc = (c[2]-.5*c[1]**2/c[0])*(2./3.)
                assert (b[0] > 0).all() and (c[0] > 0).all()
                assert (pb > 0).all() and (pc > 0).all()
                assert (b[3] > 0).all() and (c[3] > 0).all()
                def lambda_range(state):
                    ratio = np.abs(np.gradient(state[3], 1./n))/state[3]
                    values = (2.+ratio)/(6.+3.*ratio+ratio*ratio)
                    return float(np.min(values)), float(np.max(values))
                lb_min, lb_max = lambda_range(b)
                lc_min, lc_max = lambda_range(c)
                dp = np.abs(pb-pc)
                rel = dp/pc
                i_abs = int(np.argmax(dp))
                i_rel = int(np.argmax(rel))
                rows.append(dict(case=case, n=n,
                                 pressure_l1=float(np.mean(dp)),
                                 pressure_linf=float(dp[i_abs]),
                                 pressure_linf_cell=i_abs,
                                 pressure_max_relative=float(rel[i_rel]),
                                 pressure_max_relative_cell=i_rel,
                                 pressure_C_at_max_relative=float(pc[i_rel]),
                                 Er_l1=float(np.mean(np.abs(b[3]-c[3]))),
                                 min_rho_B=float(np.min(b[0])),
                                 min_rho_C=float(np.min(c[0])),
                                 min_pressure_B=float(np.min(pb)),
                                 min_pressure_C=float(np.min(pc)),
                                 min_Er_B=float(np.min(b[3])),
                                 min_Er_C=float(np.min(c[3])),
                                 lambda_cell_min_B=lb_min,
                                 lambda_cell_max_B=lb_max,
                                 lambda_cell_min_C=lc_min,
                                 lambda_cell_max_C=lc_max))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
