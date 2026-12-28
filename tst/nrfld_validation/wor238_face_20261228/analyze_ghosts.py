#!/usr/bin/env python3
"""Compare first-stage periodic ghost cells with their owning active cells."""
import argparse
import csv
import glob
from collections import defaultdict
from pathlib import Path


def key(row, n):
    return tuple(round((float(row[q]) % 1.0) * n - .5) % n
                 for q in ('x', 'y', 'z'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--n', type=int, default=16)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    summary = []
    for run in sorted(args.root.glob('*_A')):
        files = glob.glob(str(run/'faces'/'ghost_gid*.csv'))
        if not files:
            raise RuntimeError(f'no ghost CSV: {run}')
        data = []
        for path in files:
            with open(path) as f:
                data.extend(csv.DictReader(f))
        owners = {key(r, args.n): r for r in data if int(r['depth']) == 0}
        if len(owners) != args.n**3:
            raise RuntimeError(f'owners {len(owners)} != {args.n**3}: {run}')
        groups = defaultdict(list)
        for r in data:
            depth = int(r['depth'])
            if depth == 0:
                continue
            owner = owners.get(key(r, args.n))
            if owner is None:
                raise RuntimeError(f'unowned ghost {r}: {run}')
            same_rank = int(r['rank']) == int(owner['rank'])
            g = (run.name, depth, int(r['outside_axes']),
                 'same_rank' if same_rank else 'cross_rank')
            for field in ('Er', 'sigma_R', 'lambda', 'zeta'):
                if r[field] == '':
                    continue
                groups[g, field].append(abs(float(r[field])-float(owner[field])))
        for (g, field), diffs in sorted(groups.items()):
            summary.append(dict(layout=g[0], depth=g[1], outside_axes=g[2],
                                rank_pair=g[3], field=field, count=len(diffs),
                                Linf=max(diffs)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(summary)
    for field in ('Er', 'sigma_R', 'lambda', 'zeta'):
        rows = [r for r in summary if r['field'] == field]
        print(field, 'comparisons', sum(r['count'] for r in rows),
              'max_abs', max(r['Linf'] for r in rows))


if __name__ == '__main__':
    main()
