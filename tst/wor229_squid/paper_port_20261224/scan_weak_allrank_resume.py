#!/usr/bin/env python3
"""Resume the compute-node all-rank scan from complete three-variant jobs."""
import csv
import os
from collections import defaultdict
from pathlib import Path
from scan_weak_allrank import ROOT,FIELDS,one

HERE=Path(__file__).resolve().parent
CHECKPOINT=HERE/'weak_allrank_runs.csv'
RESUME=HERE/'weak_allrank_runs_resume.csv'
VARIANTS=('hd','mhd','mhd_fld')


def rows_from(path):
    if not path.exists():return []
    with path.open(newline='') as f:return list(csv.DictReader(f))


def complete_groups(rows):
    groups=defaultdict(dict)
    for row in rows:
        job=row['job'];variant=row['variant']
        if variant in groups[job]:raise ValueError('duplicate {} {}'.format(job,variant))
        groups[job][variant]=row
    return {job:group for job,group in groups.items() if set(group)==set(VARIANTS)}


def main():
    jobs=sorted((*ROOT.glob('series64_n*_0:*.sqd'),
                 *ROOT.glob('trio64_n*_0:*.sqd')))
    jobs=[j for j in jobs if (j/'complete.txt').read_text().strip()=='PASS']
    if len(jobs)!=140:raise ValueError('expected 140 jobs, got {}'.format(len(jobs)))
    old=complete_groups(rows_from(CHECKPOINT))
    previous=complete_groups(rows_from(RESUME))
    if len(previous)>len(old):old=previous
    print('checkpoint complete jobs {}/140'.format(len(old)),flush=True)
    with RESUME.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader()
        for job in jobs:
            if job.name in old:
                for variant in VARIANTS:writer.writerow(old[job.name][variant])
        f.flush()
        for index,job in enumerate(jobs,1):
            if job.name in old:continue
            nodes=int(job.name.split('_')[1][1:])
            for variant in VARIANTS:writer.writerow(one(job,nodes,variant))
            f.flush()
            if index%10==0 or index==len(jobs):
                print('scanned through {}/140 jobs'.format(index),flush=True)
    rows=rows_from(RESUME)
    if len(rows)!=420 or len(complete_groups(rows))!=140:
        raise ValueError('incomplete final scan: {} rows'.format(len(rows)))
    os.replace(str(RESUME),str(CHECKPOINT))
    print('PASS 420 all-rank variant rows',flush=True)


if __name__=='__main__':main()
