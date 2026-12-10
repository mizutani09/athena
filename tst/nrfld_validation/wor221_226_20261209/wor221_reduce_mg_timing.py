#!/usr/bin/env python3
"""Median and observed range of five independent local launches."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import statistics


FIELDS = ('linear_wall_first_solve', 'process_wall', 'peak_rss_kib')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('launches', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    groups = defaultdict(list)
    with args.launches.open() as stream:
        for row in csv.DictReader(stream):
            groups[(row['case'], row['method'])].append(row)
    result = []
    for (case, method), rows in sorted(groups.items()):
        if len(rows) != 5 or any(int(r['success']) != 1 for r in rows):
            raise RuntimeError(f'not five successful launches: {case}, {method}')
        entry = dict(case=case, method=method, launches=len(rows),
                     first_solve_iterations=rows[0]['iterations_first_solve'],
                     first_solve_true_residual=rows[0]['true_residual_first_solve'],
                     newton_iterations=rows[0]['newton_iterations'])
        for field in FIELDS:
            values = [float(r[field]) for r in rows]
            entry[field + '_median'] = statistics.median(values)
            entry[field + '_min'] = min(values)
            entry[field + '_max'] = max(values)
        result.append(entry)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)


if __name__ == '__main__':
    main()
