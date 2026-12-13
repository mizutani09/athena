#!/usr/bin/env python3
"""Matched periodic Gaussian uniform/SMR accuracy and compute-phase timing."""
import csv
import json
import statistics
from pathlib import Path

import h5py

from analyze_central_cube_20261213 import metrics,snapshot,solver,uniform

root=Path('/home/kosuke/simulation/wor216_guard_speed_20261213')
reference=uniform(snapshot(root/'gridfix_1_uniform128',-1))
rows=[]
for rep in (1,2,3):
    for grid in ('uniform64','smr64','uniform128'):
        directory=root/f'gridfix_{rep}_{grid}'
        if not (directory/'status.txt').exists(): continue
        status=int((directory/'status.txt').read_text().split('=')[1])
        row=dict(repeat=rep,grid=grid,returncode=status)
        if status==0:
            profiles=[json.loads(p.read_text()) for p in directory.glob('performance_rank*.json')]
            if len(profiles)!=64: raise ValueError((directory,len(profiles)))
            n=len(profiles[0]['steps'])
            row.update(timed_steps=n,
                max_rank_compute_step=max((p['wall_seconds']-p['seconds']['output'])/n
                                          for p in profiles),
                max_rank_fld_step=max(p['seconds']['fld_solve']/n for p in profiles),
                median_rank_compute_step=statistics.median(
                    (p['wall_seconds']-p['seconds']['output'])/n for p in profiles))
            with h5py.File(snapshot(directory,-1)) as h:
                row['active_cells']=len(h['Levels'])*512
                row['meshblocks']=len(h['Levels'])
            row.update(metrics(snapshot(directory,-1),reference))
            row.update(solver(directory))
        rows.append(row)
out=Path(__file__).resolve().parent/'results/guard_grid_tradeoff_20261213.csv'
keys=list(dict.fromkeys(k for row in rows for k in row))
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows(rows)
for grid in ('uniform64','smr64','uniform128'):
    subset=[r for r in rows if r['grid']==grid and r['returncode']==0]
    if subset:
        print(grid,'cells',subset[0]['active_cells'],
              'L1',subset[0]['L1'],
              'compute_step_median',statistics.median(r['max_rank_compute_step'] for r in subset))
