#!/usr/bin/env python3
"""Join 70 SQUID HD+FLD runs with all-rank receipts and old HD medians."""
import csv
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median,quantiles

HERE=Path(__file__).resolve().parent
FIELDS=('job_id','nodes','ranks','start','end','node_hosts','input_sha256',
        'binary_sha256','rank0_step_seconds','max_rank_step_seconds',
        'rank0_vs_max_percent','fld_solve_seconds','explicit_seconds',
        'fld_fraction','fgmres_iterations_per_solve','max_true_residual',
        'max_newton_residual','max_rank_rss_kb','throughput_mzone_s_rank',
        'elapsed_node_hours')
SUMMARY=('nodes','ranks','complete_runs','median_step_seconds','q1_step_seconds',
         'q3_step_seconds','median_max_rank_step_seconds',
         'weak_efficiency','median_throughput_mzone_s_rank',
         'q1_throughput_mzone_s_rank','q3_throughput_mzone_s_rank',
         'median_fld_solve_seconds','median_explicit_seconds',
         'median_fld_fraction','median_fgmres_iterations_per_solve',
         'max_true_residual','max_newton_residual',
         'median_max_rank_rss_kb','max_max_rank_rss_kb',
         'old_hd_median_step_seconds','unpaired_ratio_of_medians_hd_fld_over_old_hd',
         'measured_node_hours')


def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def quart(values):
    values=list(values)
    if len(values)==1:return values[0],values[0],values[0]
    q1,_,q3=quantiles(values,n=4,method='inclusive')
    return median(values),q1,q3


def when(s):
    # SQUID date -Ins writes a comma and nine fractional digits.
    s=s.replace(',','.')
    s=re.sub(r'(\.\d{6})\d+([+-]\d\d:\d\d)$',r'\1\2',s)
    return datetime.fromisoformat(s)


def main():
    original=read(HERE/'new_runs.csv')
    primary={r['job_id']:r for r in original
             if r['series']=='hd_fld_weak' and r['status']=='PASS'}
    allrank={r['job_id']:r for r in read(HERE/'hd_fld_allrank_runs.csv')}
    if len(primary)!=70 or set(primary)!=set(allrank):
        raise ValueError('expected 70 matching HD+FLD runs, got {} and {}'.format(len(primary),len(allrank)))
    old={int(r['nodes']):float(r['median_complete_step_seconds'])
         for r in read(HERE/'weak_summary.csv') if r['variant']=='hd'}
    rows=[]
    for job_id,r in sorted(primary.items()):
        a=allrank[job_id]
        nodes=int(r['nodes']);ranks=64*nodes
        assert int(a['ranks'])==ranks and int(a['allrank_count'])==ranks
        t=float(r['rank0_step_seconds']);peak=float(a['max_rank_complete_step_seconds'])
        assert abs(t-float(a['rank0_complete_step_seconds']))<1e-10
        elapsed=(when(r['end'])-when(r['start'])).total_seconds()
        rows.append(dict(job_id=job_id,nodes=nodes,ranks=ranks,
            start=r['start'],end=r['end'],node_hosts=r['node_hosts'],
            input_sha256=r['input_sha256'],binary_sha256=r['binary_sha256'],
            rank0_step_seconds=t,max_rank_step_seconds=peak,
            rank0_vs_max_percent=100*(peak/t-1),
            fld_solve_seconds=float(r['rank0_fld_solve_seconds']),
            explicit_seconds=float(r['rank0_explicit_seconds']),
            fld_fraction=float(r['rank0_fld_fraction']),
            fgmres_iterations_per_solve=float(r['fgmres_iterations_per_solve']),
            max_true_residual=float(r['true_residual_max']),
            max_newton_residual=float(r['newton_max_residual_max']),
            max_rank_rss_kb=int(a['max_rank_rss_kb']),
            throughput_mzone_s_rank=float(r['throughput_mzone_s_rank']),
            elapsed_node_hours=nodes*elapsed/3600))
    with (HERE/'hd_fld_runs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    by=defaultdict(list)
    for r in rows:by[r['nodes']].append(r)
    base=median(r['rank0_step_seconds'] for r in by[1])
    summaries=[]
    for nodes,rr in sorted(by.items()):
        t,q1,q3=quart(r['rank0_step_seconds'] for r in rr)
        rate,rq1,rq3=quart(r['throughput_mzone_s_rank'] for r in rr)
        summaries.append(dict(nodes=nodes,ranks=64*nodes,complete_runs=len(rr),
          median_step_seconds=t,q1_step_seconds=q1,q3_step_seconds=q3,
          median_max_rank_step_seconds=median(r['max_rank_step_seconds'] for r in rr),
          weak_efficiency=base/t,
          median_throughput_mzone_s_rank=rate,
          q1_throughput_mzone_s_rank=rq1,q3_throughput_mzone_s_rank=rq3,
          median_fld_solve_seconds=median(r['fld_solve_seconds'] for r in rr),
          median_explicit_seconds=median(r['explicit_seconds'] for r in rr),
          median_fld_fraction=median(r['fld_fraction'] for r in rr),
          median_fgmres_iterations_per_solve=median(r['fgmres_iterations_per_solve'] for r in rr),
          max_true_residual=max(r['max_true_residual'] for r in rr),
          max_newton_residual=max(r['max_newton_residual'] for r in rr),
          median_max_rank_rss_kb=median(r['max_rank_rss_kb'] for r in rr),
          max_max_rank_rss_kb=max(r['max_rank_rss_kb'] for r in rr),
          old_hd_median_step_seconds=old[nodes],
          unpaired_ratio_of_medians_hd_fld_over_old_hd=t/old[nodes],
          measured_node_hours=sum(r['elapsed_node_hours'] for r in rr)))
    with (HERE/'hd_fld_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=SUMMARY,lineterminator='\n')
        writer.writeheader();writer.writerows(summaries)
    print('HD+FLD runs={} node_hours={:.6f}'.format(len(rows),sum(r['elapsed_node_hours'] for r in rows)))


if __name__=='__main__':main()
