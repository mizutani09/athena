#!/usr/bin/env python3
"""Reduce SQUID eight-rank 3D coupled restart measurements and failures."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median,quantiles

ROOT=Path(__file__).resolve().parent
FIELDS=('job_id','method','restart','repeat','status','peak_rank_rss_kb',
        'rank0_step_seconds','max_rank_step_seconds','rank0_fld_solve_seconds',
        'max_rank_fld_solve_seconds','fgmres_calls_timed',
        'fgmres_iterations_timed','fgmres_iterations_per_solve',
        'newton_iterations_timed','max_true_residual_timed',
        'cap_iterations','cap_true_residual','elapsed_to_failure_s')
SUM=('method','restart','attempted','completed','fgmres_400_cap',
     'timeout','failed_other','median_max_rank_step_seconds',
     'q1_max_rank_step_seconds','q3_max_rank_step_seconds',
     'median_max_rank_fld_solve_seconds','median_iterations_per_solve',
     'max_true_residual_timed','median_peak_rank_rss_kb',
     'median_cap_true_residual')
SOLVE=re.compile(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([\d.eE+-]+)')
CAP=re.compile(r'(?:iterations=400 relative_residual=|after 400 iterations, relative_residual=)([\d.eE+-]+)')
RSS=re.compile(r'maxrss_kb=(\d+)')
ELAPSED=re.compile(r'elapsed_s=([\d.]+)')


def quart(vals):
    vals=list(vals)
    if not vals:return ('','','')
    if len(vals)==1:return vals[0],vals[0],vals[0]
    q1,_,q3=quantiles(vals,n=4,method='inclusive')
    return median(vals),q1,q3


def one(run,job_id):
    match=re.fullmatch(r'(fgmres_none|fgmres_mg)_r(8|20|64)_([1-5])',run.name)
    method,width,repeat=match.groups()
    status=(run/'complete.txt').read_text().strip().split()[0] if (run/'complete.txt').exists() else 'INCOMPLETE'
    row=dict.fromkeys(FIELDS,'')
    row.update(job_id=job_id,method=method,restart=int(width),repeat=int(repeat),status=status)
    if not (run/'stdout.log').exists():return row
    log=(run/'stdout.log').read_text()
    solves=[(int(k),float(v)) for k,v in SOLVE.findall(log)]
    resources=[]
    for p in run.glob('resources_*.txt'):
        hit=RSS.search(p.read_text())
        if hit:resources.append(int(hit.group(1)))
    if resources:row['peak_rank_rss_kb']=max(resources)
    if status=='PASS':
        walls=[];fld=[];newton=[]
        for rank in range(8):
            d=json.loads((run/'performance_rank{}.json'.format(rank)).read_text())
            assert d['warmup']==1 and len(d['steps'])==5,(run,rank)
            walls.append(d['wall_seconds']/5)
            fld.append(d['seconds']['fld_solve']/5)
            if rank==0:newton=[s['newton_iterations'] for s in d['steps']]
        # The warm-up may use more than one Newton correction. Associate each
        # FGMRES summary with the following [NR] cycle rather than dropping
        # exactly one call.
        by_cycle={}
        pending=[]
        for line in log.splitlines():
            hit=SOLVE.search(line)
            if hit:pending.append((int(hit.group(1)),float(hit.group(2))))
            if line.startswith('[NR]'):
                cycle_hit=re.search(r'\bcycle=(\d+)',line)
                if cycle_hit:
                    cycle=int(cycle_hit.group(1))
                    by_cycle.setdefault(cycle,[]).extend(pending)
                    pending=[]
        assert not pending and set(range(6)).issubset(by_cycle),(run,by_cycle.keys())
        timed=[pair for cycle in range(1,6) for pair in by_cycle[cycle]]
        row.update(rank0_step_seconds=walls[0],max_rank_step_seconds=max(walls),
                   rank0_fld_solve_seconds=fld[0],max_rank_fld_solve_seconds=max(fld),
                   fgmres_calls_timed=len(timed),
                   fgmres_iterations_timed=sum(k for k,_ in timed),
                   fgmres_iterations_per_solve=sum(k for k,_ in timed)/len(timed),
                   newton_iterations_timed=sum(newton),
                   max_true_residual_timed=max(v for _,v in timed))
    elif status=='FGMRES_400_CAP':
        hit=CAP.search(log)
        if hit:
            row['cap_iterations']=400;row['cap_true_residual']=float(hit.group(1))
        resfile=run/'resources_0.txt'
        if resfile.exists():
            hit=ELAPSED.search(resfile.read_text())
            if hit:row['elapsed_to_failure_s']=float(hit.group(1))
    return row


def main():
    rows=[]
    for job in ROOT.glob('practical_restart_0:*.sqd'):
        job_id=re.search(r':(\d+)\.sqd$',job.name).group(1)
        for run in job.iterdir():
            if run.is_dir() and re.fullmatch(r'(fgmres_none|fgmres_mg)_r(8|20|64)_([1-5])',run.name):
                rows.append(one(run,job_id))
    rows.sort(key=lambda r:(r['method'],r['restart'],r['repeat']))
    with (ROOT/'practical_runs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    groups=defaultdict(list)
    for r in rows:groups[(r['method'],r['restart'])].append(r)
    summaries=[]
    for (method,width),rr in sorted(groups.items()):
        passed=[r for r in rr if r['status']=='PASS']
        def vals(k):return [float(r[k]) for r in passed if r[k]!='']
        t,q1,q3=quart(vals('max_rank_step_seconds'))
        caps=[float(r['cap_true_residual']) for r in rr if r['cap_true_residual']!='']
        summaries.append(dict(method=method,restart=width,attempted=len(rr),
           completed=len(passed),fgmres_400_cap=sum(r['status']=='FGMRES_400_CAP' for r in rr),
           timeout=sum(r['status']=='TIMEOUT' for r in rr),
           failed_other=sum(r['status']=='FAILED_OTHER' for r in rr),
           median_max_rank_step_seconds=t,q1_max_rank_step_seconds=q1,
           q3_max_rank_step_seconds=q3,
           median_max_rank_fld_solve_seconds=median(vals('max_rank_fld_solve_seconds'))
             if vals('max_rank_fld_solve_seconds') else '',
           median_iterations_per_solve=median(vals('fgmres_iterations_per_solve'))
             if vals('fgmres_iterations_per_solve') else '',
           max_true_residual_timed=max(vals('max_true_residual_timed'))
             if vals('max_true_residual_timed') else '',
           median_peak_rank_rss_kb=median(vals('peak_rank_rss_kb'))
             if vals('peak_rank_rss_kb') else '',
           median_cap_true_residual=median(caps) if caps else ''))
    with (ROOT/'practical_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=SUM,lineterminator='\n')
        writer.writeheader();writer.writerows(summaries)
    print('runs={} PASS={}'.format(len(rows),sum(r['status']=='PASS' for r in rows)))


if __name__=='__main__':main()
