#!/usr/bin/env python3
"""Aggregate per-rank read-only FGMRES timers from two guard problems."""
import csv
import re
import statistics
from pathlib import Path

root=Path('/home/kosuke/simulation/wor216_guard_speed_20261213')
pattern=re.compile(r'\[WOR216_FGMRES_PROFILE\] rank=(\d+) cycle=(\d+) '
                   r'iterations=(\d+) total=([0-9.e+-]+) '
                   r'apply=([0-9.e+-]+) preconditioner=([0-9.e+-]+) '
                   r'vector_reductions=([0-9.e+-]+)')
rows=[]
for problem in ('cube10','sharp_cube10'):
    d=root/f'profile_{problem}'
    if not (d/'status.txt').exists(): continue
    rank_rows=[]
    for log in d.glob('mpi-*.log'):
        found=[tuple(float(v) for v in m.groups()) for m in pattern.finditer(log.read_text())]
        if not found: raise ValueError(log)
        rank_rows.append(dict(rank=int(found[0][0]),solves=len(found),
            iterations=sum(int(v[2]) for v in found),
            total=sum(v[3] for v in found),apply=sum(v[4] for v in found),
            preconditioner=sum(v[5] for v in found),
            vector_reductions=sum(v[6] for v in found)))
    if len(rank_rows)!=112: raise ValueError((problem,len(rank_rows)))
    row=dict(problem=problem,ranks=112,solves=rank_rows[0]['solves'],
        total_median=statistics.median(r['total'] for r in rank_rows),
        total_max=max(r['total'] for r in rank_rows),
        apply_median=statistics.median(r['apply'] for r in rank_rows),
        apply_max=max(r['apply'] for r in rank_rows),
        preconditioner_median=statistics.median(r['preconditioner'] for r in rank_rows),
        preconditioner_max=max(r['preconditioner'] for r in rank_rows),
        reductions_median=statistics.median(r['vector_reductions'] for r in rank_rows),
        reductions_max=max(r['vector_reductions'] for r in rank_rows))
    row['unattributed_median']=row['total_median']-row['apply_median']-row['preconditioner_median']-row['reductions_median']
    rows.append(row)
out=Path(__file__).resolve().parent/'results/guard_fgmres_profile_20261213.csv'
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
for row in rows:print(row)
