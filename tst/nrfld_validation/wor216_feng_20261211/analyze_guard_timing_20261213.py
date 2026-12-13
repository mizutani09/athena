#!/usr/bin/env python3
"""Summarize repeated short, shared-node timing runs (exploratory only)."""
import csv
import re
from pathlib import Path

root=Path('/home/kosuke/simulation/wor216_guard_timing_20261213')
out=Path(__file__).resolve().parent/'results/guard_smooth_timing_20261213.csv'
rows=[]
for rep in range(1,4):
    for mode in ('current','high','guard'):
        d=root/f'timing_smooth_{rep}_{mode}'
        log=(d/'mpi-0.log').read_text()
        clock=(d/'time.txt').read_text()
        rows.append(dict(repeat=rep,mode=mode,
            rank0_cpu_seconds=float(re.search(r'cpu time used\s*=\s*([0-9.e+-]+)',log).group(1)),
            mpi_wall_seconds=float(re.search(r'wall_seconds=([0-9.]+)',clock).group(1)),
            launcher_max_rss_kb=int(re.search(r'max_rss_kb=(\d+)',clock).group(1)),
            fgmres_iterations=sum(int(v) for v in re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+)',log)),
            converged_steps=sum(1 for status in re.findall(r'\[NR\] status=(\w+)',log)
                                if status=='converged')))
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
print(out)
