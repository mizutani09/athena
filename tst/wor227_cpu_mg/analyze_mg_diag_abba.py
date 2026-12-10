#!/usr/bin/env python3
"""Summarize instrumented MG boundary exchange without treating timers as MPI wait."""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

FIELDS = ('isend', 'irecv', 'send_bytes', 'receive_capacity_bytes', 'iprobe',
          'test', 'completed_test', 'receive_calls', 'probe_seconds',
          'test_seconds', 'receive_seconds')


def parse_arm(path):
    by_rank = defaultdict(lambda: defaultdict(float))
    rows = 0
    for line in (path / 'stderr.log').read_text().splitlines():
        if not line.startswith('WOR227_MG_BOUNDARY '):
            continue
        vals = dict(re.findall(r'(\w+)=([^\s]+)', line))
        rank = int(vals['rank'])
        for field in FIELDS:
            by_rank[rank][field] += float(vals[field])
        rows += 1
    if set(by_rank) != set(range(128)):
        raise RuntimeError(f'{path}: missing MG rank receipts')
    result = {'rows': rows, 'rank_summary': {}}
    for field in FIELDS:
        values = [by_rank[r][field] for r in range(128)]
        result['rank_summary'][field] = {
            'min': min(values), 'median': statistics.median(values),
            'max': max(values)}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('job_dir', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    job = args.job_dir
    if (job / 'complete').read_text().strip() != 'PASS':
        raise RuntimeError('Job has no PASS marker')
    out = {'job': job.name, 'arms': {}}
    for arm in ('A1', 'B1', 'B2', 'A2'):
        out['arms'][arm] = parse_arm(job / arm)
    content = json.dumps(out, indent=2) + '\n'
    if args.output:
        args.output.write_text(content)
    else:
        print(content)


if __name__ == '__main__':
    main()
