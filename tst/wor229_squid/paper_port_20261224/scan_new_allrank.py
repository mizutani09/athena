#!/usr/bin/env python3
"""On a SQUID compute node, scan all completed HD+FLD and SMR5 rank receipts."""
import csv
import json
import re
import argparse
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'new_allrank_runs.csv'
FIELDS = ('series','job_id','nodes','ranks','allrank_count',
          'rank0_complete_step_seconds','min_rank_complete_step_seconds',
          'max_rank_complete_step_seconds','median_rank_complete_step_seconds',
          'min_rank_rss_kb','max_rank_rss_kb','median_rank_rss_kb',
          'slowest_rank','max_rss_rank')
RSS = re.compile(r'maxrss_kb=(\d+)')


def one(directory,series):
    nodes=int(re.search(r'_n(\d+)_',directory.name).group(1))
    job_id=re.search(r':(\d+)\.sqd$',directory.name).group(1)
    ranks=64*nodes
    timed=90 if series=='hd_fld_weak' else 10
    run=directory/'run'
    paths=list(run.glob('resources_*.txt'))
    if len(paths)!=ranks: raise ValueError('resource count {} {}'.format(directory,len(paths)))
    rss={}
    for p in paths:
        rank=int(p.stem.split('_')[-1]); hit=RSS.search(p.read_text())
        if rank in rss or not hit: raise ValueError(str(p))
        rss[rank]=int(hit.group(1))
    paths=list(run.glob('performance_rank*.json'))
    if len(paths)!=ranks: raise ValueError('performance count {} {}'.format(directory,len(paths)))
    walls={}
    for p in paths:
        rank=int(p.stem[len('performance_rank'):]); value=json.loads(p.read_text())
        if (rank in walls or value['rank']!=rank or value['warmup']!=1
                or len(value['steps'])!=timed): raise ValueError(str(p))
        walls[rank]=value['wall_seconds']/timed
    if set(walls)!=set(range(ranks)) or set(rss)!=set(walls): raise ValueError(str(directory))
    slow=max(walls,key=walls.get); peak=max(rss,key=rss.get)
    return dict(series=series,job_id=job_id,nodes=nodes,ranks=ranks,
                allrank_count=ranks,rank0_complete_step_seconds=walls[0],
                min_rank_complete_step_seconds=min(walls.values()),
                max_rank_complete_step_seconds=walls[slow],
                median_rank_complete_step_seconds=median(walls.values()),
                min_rank_rss_kb=min(rss.values()),max_rank_rss_kb=rss[peak],
                median_rank_rss_kb=median(rss.values()),
                slowest_rank=slow,max_rss_rank=peak)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--series',choices=('all','hd_fld_weak','smr5_strong'),default='all')
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    dirs=[]
    for series,pattern in (('hd_fld_weak','hd_fld_n*_0:*.sqd'),
                           ('smr5_strong','smr5_n*_0:*.sqd')):
        if args.series!='all' and series!=args.series:continue
        dirs.extend((series,d) for d in ROOT.glob(pattern)
                    if (d/'complete.txt').exists() and
                    (d/'complete.txt').read_text().strip()=='PASS')
    dirs.sort(key=lambda pair:(pair[0],int(re.search(r'_n(\d+)_',pair[1].name).group(1)),pair[1].name))
    with args.output.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader()
        for index,(series,directory) in enumerate(dirs,1):
            writer.writerow(one(directory,series))
            stream.flush()
            if index%5==0 or index==len(dirs):
                print('scanned {}/{}'.format(index,len(dirs)),flush=True)
    print('rows={} output={}'.format(len(dirs),args.output),flush=True)


if __name__=='__main__':main()
