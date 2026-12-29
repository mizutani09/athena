#!/usr/bin/env python3
"""Independent launches for wall and peak-process-RSS comparison."""
import csv
import argparse
from statistics import median
from run_variable import HERE, run_case

out=HERE/'performance_runs.csv'
parser=argparse.ArgumentParser()
parser.add_argument('--force',action='store_true')
args=parser.parse_args()
rows=[]
if out.exists():rows=list(csv.DictReader(out.open()))
for rep in range(1,6):
    modes=('C1','C2','C3') if rep%2 else ('C3','C2','C1')
    for mode in modes:
        tag=f'_rep{rep}'
        key=f'raw/transition_N256_{mode}{tag}'
        if any(x['run']==key for x in rows) and not args.force:continue
        row=run_case('transition',256,mode,tag=tag)
        rows=[x for x in rows if x['run']!=key]
        rows.append(row)
        with out.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
        print(rep,mode,'wall',row['wall_s'],'rss',row['peak_rss_kb'],flush=True)
for mode in ('C1','C2','C3'):
    sub=[float(x['wall_s']) for x in rows if x['mode']==mode]
    if sub:print(mode,'median',median(sub),'range',min(sub),max(sub))
