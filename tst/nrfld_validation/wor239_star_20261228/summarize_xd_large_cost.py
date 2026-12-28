#!/usr/bin/env python3
"""Summarize paired B/C XD timings by grid and wave amplitude."""
import argparse
import csv
import itertools
import random
import statistics
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    groups = defaultdict(list)
    for row in csv.DictReader(args.input.open()):
        key = (int(row['nx1']), int(row['nx2']), int(row['nx3']),
               float(row['amplitude']))
        groups[key].append(row)
    result = []
    fields = ['wall_seconds', 'explicit_integrator_seconds', 'fld_solve_seconds',
              'flux_seconds', 'riemann_seconds', 'flux_other_seconds',
              'explicit_other_seconds']
    for (nx1, nx2, nx3, amp), rows in sorted(groups.items()):
        pairs = defaultdict(dict)
        for row in rows:
            pairs[(row['job'], row['repeat'])][row['mode']] = row
        assert all(set(pair) == {'B', 'C'} for pair in pairs.values())
        paired_percent = []
        for pair in pairs.values():
            b, c = pair['B'], pair['C']
            assert b['measured_steps'] == c['measured_steps']
            paired_percent.append(100*(float(c['wall_seconds'])/
                                       float(b['wall_seconds'])-1))
        if len(paired_percent) <= 6:
            bootstrap = sorted(statistics.median(sample)
                               for sample in itertools.product(
                                   paired_percent, repeat=len(paired_percent)))
        else:
            rng = random.Random(239)
            bootstrap = sorted(statistics.median(
                rng.choices(paired_percent, k=len(paired_percent)))
                for _ in range(20000))
        def percentile(p):
            return bootstrap[round(p*(len(bootstrap)-1))]
        entry = dict(nx1=nx1, nx2=nx2, nx3=nx3, amplitude=amp,
                     pairs=len(pairs), cycles_min=min(int(row['cycles']) for row in rows),
                     cycles_max=max(int(row['cycles']) for row in rows),
                     paired_wall_percent_median=statistics.median(paired_percent),
                     paired_wall_percent_min=min(paired_percent),
                     paired_wall_percent_max=max(paired_percent),
                     paired_wall_percent_bootstrap_low=percentile(.025),
                     paired_wall_percent_bootstrap_high=percentile(.975),
                     max_newton_iterations=max(int(row['max_newton_iterations'])
                                               for row in rows),
                     failed_newton_steps=sum(int(row['failed_newton_steps'])
                                             for row in rows))
        for mode in 'BC':
            subset = [row for row in rows if row['mode'] == mode]
            for name in fields:
                entry[f'{mode}_{name}_ms'] = 1000*statistics.median(
                    float(row[name])/int(row['measured_steps']) for row in subset)
        result.append(entry)
    with args.output.open('w', newline='') as out:
        writer = csv.DictWriter(out, result[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)


if __name__ == '__main__':
    main()
