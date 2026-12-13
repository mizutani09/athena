#!/usr/bin/env python3
"""Analyze five paired coefficient-hierarchy cache trials on M-debug."""
import csv
import json
import re
import statistics
from pathlib import Path

root=Path('/home/kosuke/simulation/wor216_guard_speed_20261213')
out=Path(__file__).resolve().parent/'results/guard_mdebug_hcache_20261213.csv'
rows=[]
for rep in range(1,6):
    for mode in ('cache_off','cache_on'):
        d=root/f'hcache_{rep}_{mode}'
        if not (d/'status.txt').exists(): continue
        status=int((d/'status.txt').read_text().split('=')[1])
        row=dict(repeat=rep,mode=mode,returncode=status)
        if status==0:
            profiles=[json.loads(p.read_text()) for p in d.glob('performance_rank*.json')]
            if len(profiles)!=112: raise ValueError((d,len(profiles)))
            n=len(profiles[0]['steps'])
            if n!=10: raise ValueError((d,n))
            compute=[(p['wall_seconds']-p['seconds']['output'])/n for p in profiles]
            row.update(timed_steps=n,max_rank_compute_step=max(compute),
                       median_rank_compute_step=statistics.median(compute),
                       max_rank_fld_step=max(p['seconds']['fld_solve']/n
                                             for p in profiles))
            log=(d/'mpi-0.log').read_text()
            nr=[(s,int(v)) for s,v in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)',log)
                if s!='dt_zero_initialization']
            fg=[(int(v),float(res)) for v,res in re.findall(
                r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)',log)]
            row.update(converged=all(s=='converged' for s,v in nr),
                       newton_iterations=sum(v for s,v in nr),
                       fgmres_iterations=sum(v for v,res in fg),
                       max_true_linear_relative_residual=max((res for v,res in fg),default=float('nan')),
                       binary_sha256=re.findall(r'^([0-9a-f]{64})\s+\S*bin/athena$',
                                                (d/'hashes.txt').read_text(),re.M)[0])
        rows.append(row)
keys=list(dict.fromkeys(k for row in rows for k in row))
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows(rows)
by_mode={mode:{int(x['repeat']):x for x in rows if x['mode']==mode
              and x['returncode']==0} for mode in ('cache_off','cache_on')}
paired=sorted(by_mode['cache_off'].keys()&by_mode['cache_on'].keys())
ratios=[float(by_mode['cache_on'][i]['max_rank_compute_step'])/
        float(by_mode['cache_off'][i]['max_rank_compute_step']) for i in paired]
print('paired',len(paired),'cache on/off ratios',ratios,
      'median',statistics.median(ratios) if ratios else None)
