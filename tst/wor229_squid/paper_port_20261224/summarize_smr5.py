#!/usr/bin/env python3
"""Join rank-zero and all-rank SMR5 receipts; reduce max-rank strong scaling."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median,quantiles

HERE=Path(__file__).resolve().parent
RUN_FIELDS=('job_id','nodes','ranks','block_count_min','block_count_max',
            'rank0_step_seconds','min_rank_step_seconds','max_rank_step_seconds',
            'rank_gap_percent','rank_spread_percent',
            'max_rank_rss_kb','max_true_residual','max_newton_residual',
            'fgmres_iterations_per_solve','final_time','final_mass',
            'final_radiation_volume')
SUM_FIELDS=('nodes','ranks','complete_runs','block_count_min','block_count_max',
            'median_rank0_step_seconds','median_max_rank_step_seconds',
            'q1_max_rank_step_seconds','q3_max_rank_step_seconds',
            'speedup_max_rank','efficiency_max_rank',
            'median_rank_gap_percent','max_rank_gap_percent',
            'median_rank_spread_percent','max_rank_spread_percent',
            'median_peak_rank_rss_kb','max_peak_rank_rss_kb',
            'median_fgmres_iterations_per_solve','max_true_residual',
            'max_newton_residual','final_time_min','final_time_max',
            'final_radiation_volume_min','final_radiation_volume_max')


def read(name):
    with (HERE/name).open(newline='') as f:return list(csv.DictReader(f))


def quart(vals):
    vals=list(vals)
    if len(vals)==1:return vals[0],vals[0],vals[0]
    q1,_,q3=quantiles(vals,n=4,method='inclusive')
    return median(vals),q1,q3


def main():
    primary={r['job_id']:r for r in read('new_runs.csv')
             if r['series']=='smr5_strong' and r['status']=='PASS'}
    allrank={r['job_id']:r for r in read('smr5_allrank_runs.csv')}
    if set(primary)!=set(allrank) or len(primary)!=20:
        raise ValueError('expected 20 matching SMR5 runs; primary={} allrank={}'.format(len(primary),len(allrank)))
    rows=[]
    for job_id,r in sorted(primary.items()):
        a=allrank[job_id]
        nodes=int(r['nodes']);ranks=64*nodes
        assert int(a['ranks'])==ranks and int(a['allrank_count'])==ranks
        rank0=float(r['rank0_step_seconds']); peak=float(a['max_rank_complete_step_seconds'])
        fastest=float(a['min_rank_complete_step_seconds'])
        assert abs(rank0-float(a['rank0_complete_step_seconds']))<1e-10
        # Mesh::CalculateLoadBalance assigns equally costly static blocks in
        # contiguous rank segments; the 2752 blocks differ by at most one.
        minimum,extra=divmod(2752,ranks)
        rows.append(dict(job_id=job_id,nodes=nodes,ranks=ranks,
            block_count_min=minimum,block_count_max=minimum+bool(extra),
            rank0_step_seconds=rank0,min_rank_step_seconds=fastest,
            max_rank_step_seconds=peak,
            rank_gap_percent=100*(peak/rank0-1),
            rank_spread_percent=100*(peak/fastest-1),
            max_rank_rss_kb=int(a['max_rank_rss_kb']),
            max_true_residual=float(r['true_residual_max']),
            max_newton_residual=float(r['newton_max_residual_max']),
            fgmres_iterations_per_solve=float(r['fgmres_iterations_per_solve']),
            final_time=float(r['final_time']),final_mass=float(r['final_mass']),
            final_radiation_volume=float(r['final_radiation_volume'])))
    with (HERE/'smr5_runs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=RUN_FIELDS,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    by=defaultdict(list)
    for r in rows:by[r['nodes']].append(r)
    base=median(r['max_rank_step_seconds'] for r in by[1])
    summaries=[]
    for nodes,rr in sorted(by.items()):
        t,q1,q3=quart(r['max_rank_step_seconds'] for r in rr)
        summaries.append(dict(nodes=nodes,ranks=64*nodes,complete_runs=len(rr),
            block_count_min=rr[0]['block_count_min'],block_count_max=rr[0]['block_count_max'],
            median_rank0_step_seconds=median(r['rank0_step_seconds'] for r in rr),
            median_max_rank_step_seconds=t,q1_max_rank_step_seconds=q1,
            q3_max_rank_step_seconds=q3,speedup_max_rank=base/t,
            efficiency_max_rank=base/(nodes*t),
            median_rank_gap_percent=median(r['rank_gap_percent'] for r in rr),
            max_rank_gap_percent=max(r['rank_gap_percent'] for r in rr),
            median_rank_spread_percent=median(r['rank_spread_percent'] for r in rr),
            max_rank_spread_percent=max(r['rank_spread_percent'] for r in rr),
            median_peak_rank_rss_kb=median(r['max_rank_rss_kb'] for r in rr),
            max_peak_rank_rss_kb=max(r['max_rank_rss_kb'] for r in rr),
            median_fgmres_iterations_per_solve=median(r['fgmres_iterations_per_solve'] for r in rr),
            max_true_residual=max(r['max_true_residual'] for r in rr),
            max_newton_residual=max(r['max_newton_residual'] for r in rr),
            final_time_min=min(r['final_time'] for r in rr),
            final_time_max=max(r['final_time'] for r in rr),
            final_radiation_volume_min=min(r['final_radiation_volume'] for r in rr),
            final_radiation_volume_max=max(r['final_radiation_volume'] for r in rr)))
    with (HERE/'smr5_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=SUM_FIELDS,lineterminator='\n')
        writer.writeheader();writer.writerows(summaries)
    print('SMR5 runs={} sizes={}'.format(len(rows),len(summaries)))


if __name__=='__main__':main()
