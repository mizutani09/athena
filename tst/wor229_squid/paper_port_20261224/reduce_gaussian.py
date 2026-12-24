#!/usr/bin/env python3
"""Reduce SQUID Gaussian first-solve and eight-rank two-step measurements."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median,quantiles

ROOT=Path(__file__).resolve().parent
FIELDS=('series','job_id','mesh','method','repeat','status','ranks','timed_steps',
        'first_solve_seconds','first_solve_iterations','first_solve_q',
        'first_solve_true_residual','peak_rank_rss_kb','rank0_complete_step_seconds',
        'max_rank_complete_step_seconds','rank0_fld_solve_seconds',
        'max_rank_fld_solve_seconds','newton_iterations_timed',
        'fgmres_iterations_timed','failure_reason')
SUMMARY=('series','mesh','method','ranks','complete_runs','median_first_solve_seconds',
         'q1_first_solve_seconds','q3_first_solve_seconds',
         'median_first_solve_iterations','median_first_solve_q',
         'max_first_solve_true_residual','median_peak_rank_rss_kb',
         'maximum_peak_rank_rss_kb','median_max_rank_complete_step_seconds',
         'q1_max_rank_complete_step_seconds','q3_max_rank_complete_step_seconds',
         'median_max_rank_fld_solve_seconds')
RSS=re.compile(r'maxrss_kb=(\d+)')


def parse_fields(line): return dict(re.findall(r'(\w+)=([^\s]+)',line))


def quart(vals):
    vals=list(vals)
    if not vals: return ('','','')
    if len(vals)==1: return vals[0],vals[0],vals[0]
    a,_,b=quantiles(vals,n=4,method='inclusive')
    return median(vals),a,b


def one(run,series,job_id):
    mesh,tail=run.name.split('_',1)
    method,repeat=tail.rsplit('_',1)
    ranks=1 if series=='first_solve' else 8
    row=dict.fromkeys(FIELDS,'')
    row.update(series=series,job_id=job_id,mesh=mesh,method=method,
               repeat=repeat,ranks=ranks,status='PASS' if (run/'complete.txt').exists() else 'FAIL')
    if row['status']!='PASS':
        row['failure_reason']=(run/'exit_status.txt').read_text().strip() if (run/'exit_status.txt').exists() else 'missing completion receipt'
        return row
    log=(run/'stdout.log').read_text()
    if series=='first_solve':
        tag='[WOR221_MG_RICHARDSON_FINAL]' if method=='diagnostic_mg' else '[LINEAR_FGMRES]'
        line=next(line for line in log.splitlines() if line.startswith(tag))
        info=parse_fields(line)
        k=int(info['iterations']); residual=float(info.get('true',info.get('relative_residual')))
        seconds=float(info.get('wall_sec',info.get('linear_wall_seconds')))
        row.update(first_solve_seconds=seconds,first_solve_iterations=k,
                   first_solve_q=residual**(1/k),first_solve_true_residual=residual,
                   timed_steps=0)
    else:
        walls=[];fld=[];rss=[]
        for rank in range(8):
            d=json.loads((run/'performance_rank{}.json'.format(rank)).read_text())
            assert d['warmup']==1 and len(d['steps'])==1
            walls.append(d['wall_seconds']);fld.append(d['seconds']['fld_solve'])
            hit=RSS.search((run/'resources_{}.txt'.format(rank)).read_text())
            assert hit
            rss.append(int(hit.group(1)))
        solves=[parse_fields(line) for line in log.splitlines() if line.startswith('[LINEAR_FGMRES]')]
        assert len(solves)==2
        row.update(timed_steps=1,rank0_complete_step_seconds=walls[0],
                   max_rank_complete_step_seconds=max(walls),
                   rank0_fld_solve_seconds=fld[0],max_rank_fld_solve_seconds=max(fld),
                   newton_iterations_timed=d['steps'][0]['newton_iterations'],
                   fgmres_iterations_timed=int(solves[-1]['iterations']),
                   first_solve_seconds=float(solves[0]['linear_wall_seconds']),
                   first_solve_iterations=int(solves[0]['iterations']),
                   first_solve_true_residual=float(solves[0]['relative_residual']))
        row['first_solve_q']=float(row['first_solve_true_residual'])**(1/int(row['first_solve_iterations']))
        row['peak_rank_rss_kb']=max(rss)
    if series=='first_solve':
        hit=RSS.search((run/'resources_0.txt').read_text())
        assert hit
        row['peak_rank_rss_kb']=int(hit.group(1))
    return row


def main():
    jobs=[]
    jobs.extend(('first_solve',p) for p in ROOT.glob('gaussian_matrix_0:*.sqd'))
    jobs.extend(('two_step',p) for p in ROOT.glob('gaussian_8rank_0:*.sqd'))
    rows=[]
    for series,job in jobs:
        job_id=re.search(r':(\d+)\.sqd$',job.name).group(1)
        for run in sorted(job.glob('*_*_[1-5]')):
            if run.is_dir(): rows.append(one(run,series,job_id))
    with (ROOT/'gaussian_runs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    groups=defaultdict(list)
    for row in rows:
        if row['status']=='PASS':
            groups[(row['series'],row['mesh'],row['method'])].append(row)
    summaries=[]
    for (series,mesh,method),rr in sorted(groups.items()):
        def values(key): return [float(r[key]) for r in rr if r[key]!='']
        t,q1,q3=quart(values('first_solve_seconds'))
        st,sq1,sq3=quart(values('max_rank_complete_step_seconds'))
        summaries.append(dict(series=series,mesh=mesh,method=method,
             ranks=rr[0]['ranks'],complete_runs=len(rr),
             median_first_solve_seconds=t,q1_first_solve_seconds=q1,
             q3_first_solve_seconds=q3,
             median_first_solve_iterations=median(values('first_solve_iterations')),
             median_first_solve_q=median(values('first_solve_q')),
             max_first_solve_true_residual=max(values('first_solve_true_residual')),
             median_peak_rank_rss_kb=median(values('peak_rank_rss_kb')),
             maximum_peak_rank_rss_kb=max(values('peak_rank_rss_kb')),
             median_max_rank_complete_step_seconds=st,
             q1_max_rank_complete_step_seconds=sq1,
             q3_max_rank_complete_step_seconds=sq3,
             median_max_rank_fld_solve_seconds=median(values('max_rank_fld_solve_seconds'))
               if values('max_rank_fld_solve_seconds') else ''))
    with (ROOT/'gaussian_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=SUMMARY,lineterminator='\n')
        writer.writeheader();writer.writerows(summaries)
    print('runs={} PASS={} summary={}'.format(len(rows),sum(r['status']=='PASS' for r in rows),len(summaries)))


if __name__=='__main__':main()
