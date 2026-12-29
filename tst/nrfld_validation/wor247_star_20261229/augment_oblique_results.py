#!/usr/bin/env python3
"""Attach NR and FGMRES convergence counts from preserved pulse logs."""
import csv
import re

from run_fixed import HERE


def main():
    path = HERE / 'oblique_results.csv'
    rows = list(csv.DictReader(path.open()))
    for row in rows:
        log = (HERE / row['run'] / 'run.log').read_text()
        nr = re.findall(r'\[NR\] status=(\w+) iterations=(\d+)', log)
        linear = [int(x) for x in re.findall(
            r'\[LINEAR_FGMRES\] iterations=(\d+)', log)]
        row.update(nr_max=max((int(n) for _, n in nr), default=-1),
                   nr_bad=sum(status not in ('converged', 'dt_zero_initialization')
                              for status, _ in nr),
                   fgmres_max=max(linear, default=-1))
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
