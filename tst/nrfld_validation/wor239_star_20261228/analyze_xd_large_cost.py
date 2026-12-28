#!/usr/bin/env python3
"""Extract max-rank wall and nested phase times from XD paired runs."""
import argparse
import csv
import json
import re
from pathlib import Path


def extract(root, fallback=None):
    rows = []
    job_log = (root.parent / f'{root.name}.out').read_text()
    meta = re.search(r'grid=(\d+)x(\d+)x(\d+) tlim=([^ ]+) amp=([^ ]+)', job_log)
    if meta:
        nx1, nx2, nx3 = map(int, meta.group(1, 2, 3))
        tlim, amplitude = map(float, meta.group(4, 5))
    else:
        assert fallback is not None, root
        nx1, nx2, nx3, tlim, amplitude = fallback
    for folder in sorted(root.glob('r*_*')):
        match = re.fullmatch(r'r(\d+)_([BC])', folder.name)
        if not match:
            continue
        repeat, mode = int(match[1]), match[2]
        perf = [json.loads((folder / f'performance_rank{rank}.json').read_text())
                for rank in (0, 1)]
        cost = [json.loads((folder / f'wor239_cost_rank{rank}.json').read_text())
                for rank in (0, 1)]
        log = (folder / 'run.log').read_text()
        assert f'[WOR239_STAR_CONFIG] mode={mode} ' in log
        assert 'Terminating on time limit' in log and 'FATAL ERROR' not in log
        cycles = int(re.search(r'time=[\deE+.-]+ cycle=(\d+)', log)[1])
        steps = len(perf[0]['steps'])
        assert steps == cycles - perf[0]['warmup']
        assert len(perf[1]['steps']) == steps
        row = dict(job=root.name, nx1=nx1, nx2=nx2,
                   nx3=nx3, tlim=tlim, amplitude=amplitude,
                   repeat=repeat, mode=mode, cycles=cycles,
                   measured_steps=steps, wall_seconds=max(p['wall_seconds'] for p in perf),
                   cpu_seconds=float(re.search(r'cpu time used\s*=\s*([\deE+.-]+)', log)[1]),
                   flux_seconds=max(p['flux_seconds'] for p in cost),
                   riemann_seconds=max(p['riemann_seconds'] for p in cost),
                   max_newton_iterations=max(s['newton_iterations'] for p in perf
                                             for s in p['steps']),
                   failed_newton_steps=sum(s['newton_reason'] != 'converged'
                                           for s in perf[0]['steps']))
        for phase in perf[0]['seconds']:
            row[f'{phase}_seconds'] = max(p['seconds'][phase] for p in perf)
        row['flux_other_seconds'] = row['flux_seconds'] - row['riemann_seconds']
        row['explicit_other_seconds'] = row['explicit_integrator_seconds'] - row['flux_seconds']
        rows.append(row)
    assert rows and len(rows) % 2 == 0
    for repeat in {r['repeat'] for r in rows}:
        assert {r['mode'] for r in rows if r['repeat'] == repeat} == {'B', 'C'}
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--fallback-grid', nargs=3, type=int, metavar=('NX1', 'NX2', 'NX3'))
    parser.add_argument('--fallback-tlim', type=float)
    parser.add_argument('--fallback-amplitude', type=float, default=0.)
    args = parser.parse_args()
    fallback = None
    if args.fallback_grid is not None:
        assert args.fallback_tlim is not None
        fallback = (*args.fallback_grid, args.fallback_tlim,
                    args.fallback_amplitude)
    rows = [row for root in args.roots for row in extract(root, fallback)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as out:
        writer = csv.DictWriter(out, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
