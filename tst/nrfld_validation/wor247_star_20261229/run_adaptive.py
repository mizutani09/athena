#!/usr/bin/env python3
"""Practical-CFL control: total steps and wall time with free timestep."""
import csv
from run_variable import HERE, run_case


def main():
    out = HERE / 'adaptive_results.csv'
    rows = []
    for case in ('transition', 'opacity_jump', 'contact_transition',
                 'moving_no_diffusion'):
        for mode in ('C1', 'C2', 'C3'):
            row = run_case(case, 256, mode, tag='_adaptive', adaptive=True)
            rows.append(row)
            with out.open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
            print(case, mode, row['success'], row['steps'],
                  row['max_dt'], row['wall_s'], flush=True)
            if row['success'] != 1:
                raise RuntimeError(row['run'])


if __name__ == '__main__':
    main()
