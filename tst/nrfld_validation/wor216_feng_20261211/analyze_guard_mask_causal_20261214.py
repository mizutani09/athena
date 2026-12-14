#!/usr/bin/env python3
"""Reproduce the static/adaptive and restart ablation for the guarded face mask."""
import argparse
import csv
import re
from pathlib import Path

from analyze_guard_topology_restart_20261214 import compare, output_at


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    rows = []
    for mode in ('current_geom', 'skipcompare_before', 'skipcompare_skip', 'skipany'):
        a = args.root / f'{mode}_static'
        b = args.root / f'{mode}_adaptive'
        if output_at(a) and output_at(b):
            x = compare(output_at(a), output_at(b))
            rows.append(dict(test=f'{mode}_static_vs_adaptive',
                             max_abs=x['max_abs'], same_topology=x['same_topology'],
                             time=x['time_a']))
    for mode in ('restart_current_static', 'restart_static',
                 'restart_skipzero_static', 'restart_skipany_static'):
        a = args.root / mode / 'direct'
        b = args.root / mode / 'resumed'
        if output_at(a) and output_at(b):
            x = compare(output_at(a), output_at(b))
            rows.append(dict(test=f'{mode}_direct_vs_resumed',
                             max_abs=x['max_abs'], same_topology=x['same_topology'],
                             time=x['time_a']))
    for mode in ('trace_static', 'trace_adaptive', 'tracecache_static', 'tracecache_adaptive'):
        path = args.root / mode / 'run.log'
        if not path.exists():
            continue
        text = path.read_text()
        first = re.findall(r'\[W216_GUARD_FIRST\][^\n]*', text)
        cache = re.findall(r'\[W216_GUARD_CACHE\][^\n]*', text)
        rows.append(dict(test=f'{mode}_first_decisions',
                         traced_first=len(first),
                         first_high=sum('high=1' in s for s in first),
                         first_zero=sum('f0=0 c=0' in s for s in first),
                         traced_cache=len(cache),
                         cached_high=sum('high=1' in s for s in cache),
                         cached_coarse_zero=sum(' c=0 ' in s for s in cache)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row})
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, keys, lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == '__main__':
    main()
