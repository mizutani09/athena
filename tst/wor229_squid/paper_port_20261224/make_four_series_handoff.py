#!/usr/bin/env python3
"""Build a plot-ready SQUID weak-scaling table without mixing cohorts."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = (
    'variant', 'nodes', 'ranks', 'complete_runs', 'cohort',
    'median_complete_step_seconds', 'q1_complete_step_seconds',
    'q3_complete_step_seconds', 'median_throughput_mzone_s_rank',
    'q1_throughput_mzone_s_rank', 'q3_throughput_mzone_s_rank',
    'weak_efficiency',
)


def read(name):
    with (HERE / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    rows = []
    for source in read('weak_summary.csv'):
        rows.append(dict(
            variant=source['variant'], nodes=source['nodes'],
            ranks=source['ranks'], complete_runs=source['complete_runs'],
            cohort='2026-12-11 matched trio',
            median_complete_step_seconds=source['median_complete_step_seconds'],
            q1_complete_step_seconds=source['q1_complete_step_seconds'],
            q3_complete_step_seconds=source['q3_complete_step_seconds'],
            median_throughput_mzone_s_rank=source['median_throughput_mzone_s_rank'],
            q1_throughput_mzone_s_rank=source['q1_throughput_mzone_s_rank'],
            q3_throughput_mzone_s_rank=source['q3_throughput_mzone_s_rank'],
            weak_efficiency=source['weak_efficiency'],
        ))
    for source in read('hd_fld_summary.csv'):
        rows.append(dict(
            variant='hd_fld', nodes=source['nodes'], ranks=source['ranks'],
            complete_runs=source['complete_runs'],
            cohort='2026-12-24 separate HD+FLD',
            median_complete_step_seconds=source['median_step_seconds'],
            q1_complete_step_seconds=source['q1_step_seconds'],
            q3_complete_step_seconds=source['q3_step_seconds'],
            median_throughput_mzone_s_rank=source['median_throughput_mzone_s_rank'],
            q1_throughput_mzone_s_rank=source['q1_throughput_mzone_s_rank'],
            q3_throughput_mzone_s_rank=source['q3_throughput_mzone_s_rank'],
            weak_efficiency=source['weak_efficiency'],
        ))
    rows.sort(key=lambda row: (int(row['nodes']), row['variant']))
    if len(rows) != 28 or any(int(row['complete_runs']) != (10 if row['variant'] == 'hd_fld' else 20) for row in rows):
        raise ValueError('expected seven scales with 3×20 old and 1×10 new runs')
    with (HERE / 'weak_four_series_plot_ready.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('wrote 28 four-series rows')


if __name__ == '__main__':
    main()
