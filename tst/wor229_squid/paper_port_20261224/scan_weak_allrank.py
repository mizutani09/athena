#!/usr/bin/env python3
"""Run on SQUID: scan every retained rank record of the 140 valid trio jobs."""
import csv
import json
import re
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / 'weak_allrank_runs.csv'
FIELDS = ('job', 'nodes', 'ranks', 'variant', 'allrank_count',
          'rank0_complete_step_seconds', 'max_rank_complete_step_seconds',
          'median_rank_complete_step_seconds', 'max_rank_rss_kb',
          'median_rank_rss_kb', 'max_rank_rss_rank')
RESOURCE = re.compile(r'maxrss_kb=(\d+)')


def one(job, nodes, variant):
    run = job / variant
    expected = 64 * nodes
    resources = list(run.glob('resources_*.txt'))
    metrics = list(run.glob('performance_rank*.json'))
    if len(resources) != expected or len(metrics) != expected:
        raise ValueError(f'missing all-rank files: {run}: {len(resources)}/{len(metrics)}/{expected}')
    rss = {}
    for path in resources:
        rank = int(path.stem.split('_')[-1])
        match = RESOURCE.search(path.read_text())
        if not match or rank in rss:
            raise ValueError(f'invalid resource file: {path}')
        rss[rank] = int(match.group(1))
    times = {}
    for path in metrics:
        rank = int(path.stem[len('performance_rank'):])
        value = json.loads(path.read_text())
        if rank in times or value['rank'] != rank or value['warmup'] != 1 or len(value['steps']) != 90:
            raise ValueError(f'invalid performance file: {path}')
        times[rank] = value['wall_seconds'] / 90
    if set(rss) != set(range(expected)) or set(times) != set(rss):
        raise ValueError(f'rank index gap: {run}')
    peak_rank = max(rss, key=rss.get)
    return dict(job=job.name, nodes=nodes, ranks=expected, variant=variant,
                allrank_count=expected,
                rank0_complete_step_seconds=times[0],
                max_rank_complete_step_seconds=max(times.values()),
                median_rank_complete_step_seconds=median(times.values()),
                max_rank_rss_kb=rss[peak_rank],
                median_rank_rss_kb=median(rss.values()),
                max_rank_rss_rank=peak_rank)


def main():
    # A short local probe may pass one or more job directory names. The full
    # compute-node scan, with no arguments, expects exactly 140 valid jobs.
    if len(sys.argv) > 1:
        jobs = [ROOT / name for name in sys.argv[1:]]
    else:
        jobs = sorted((*ROOT.glob('series64_n*_0:*.sqd'),
                       *ROOT.glob('trio64_n*_0:*.sqd')))
        jobs = [job for job in jobs if (job / 'complete.txt').read_text().strip() == 'PASS']
        if len(jobs) != 140:
            raise ValueError(f'expected 140 complete trio jobs, found {len(jobs)}')
    rows = []
    with OUT.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        for index, job in enumerate(jobs, 1):
            nodes = int(job.name.split('_')[1][1:])
            for variant in ('hd', 'mhd', 'mhd_fld'):
                row = one(job, nodes, variant)
                writer.writerow(row)
                rows.append(row)
            stream.flush()
            if index % 10 == 0 or index == len(jobs):
                print(f'scanned {index}/{len(jobs)} jobs', flush=True)
    print(f'rows={len(rows)} output={OUT}', flush=True)


if __name__ == '__main__':
    main()
