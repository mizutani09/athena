#!/usr/bin/env python3
"""Reduce clock-only second-core one-step launches and Slurm step memory."""
import argparse
import csv
import re
import statistics
from pathlib import Path


COHORTS={
    'fgmres_mg_cna085':('fgmres_mg',[361515,361516,361517],'cna085-086'),
    'fgmres_mg_cna143':('fgmres_mg',[361472,361473,361474],'cna143-144'),
    'production_mg_cna085':('production_mg',[361501,361502,361503],'cna085-086'),
    'no_pc_cna085':('no_pc',[361478],'cna085-086'),
}


def fields(line):
    return dict(re.findall(r'([A-Za-z_]+)=([^\s]+)',line))


def elapsed_seconds(path):
    text=path.read_text()
    m=re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(\S+)',text)
    if not m:raise RuntimeError(f'no elapsed in {path}')
    p=[float(x) for x in m.group(1).split(':')]
    return p[0]*60+p[1] if len(p)==2 else p[0]*3600+p[1]*60+p[2]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,default=Path('/work/mizutaniks/wor221_124_collab_20261210'))
    ap.add_argument('--sacct',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    memory={}
    for r in csv.DictReader(a.sacct.open(),delimiter='|'):
        if r['JobID'].endswith('.0') and r['MaxRSS'].endswith('K'):
            memory[int(r['JobID'][:-2])]=float(r['MaxRSS'][:-1])/1024**2
    rows=[]
    for cohort,(method,jobs,nodes) in COHORTS.items():
        for job in jobs:
            folder=a.work/f'collapse_{method}_{job}'
            text=(folder/'run.log').read_text()
            if method=='production_mg':
                clock_lines=[x for x in text.splitlines()
                             if x.startswith('[WOR221_PRODUCTION_MG_CLOCK]')]
                line=clock_lines[0] if clock_lines else None
                if line is None:raise RuntimeError(f'missing first MG clock {job}')
                data=fields(line);iterations='';residual=''
                linear_times=[float(fields(x)['wall_sec']) for x in clock_lines]
            else:
                clock_lines=[x for x in text.splitlines()
                             if x.startswith('[LINEAR_FGMRES]')]
                line=clock_lines[0] if clock_lines else None
                if line is None:raise RuntimeError(f'missing first FGMRES summary {job}')
                data=fields(line);iterations=data['iterations'];residual=data['relative_residual']
                linear_times=[float(fields(x)['linear_wall_seconds']) for x in clock_lines]
            status=(folder/'status.txt').read_text().strip()
            nr=re.findall(r'\[NR\] status=([^ ]+) iterations=(\d+)',text)
            rows.append(dict(cohort=cohort,method=method,node_allocation=nodes,
                             job=job,status=status,
                             first_solve_iterations=iterations,
                             first_solve_true_residual=residual,
                             first_solve_wall_sec=float(data.get('linear_wall_seconds',data.get('wall_sec'))),
                             linear_solve_calls=len(linear_times),
                             sum_linear_wall_sec=sum(linear_times),
                             outer_newton_status=nr[-1][0] if nr else 'not_completed',
                             outer_newton_corrections=int(nr[-1][1]) if nr else '',
                             complete_process_wall_sec=elapsed_seconds(folder/'resources.txt'),
                             slurm_step_maxrss_gib=memory.get(job,''),
                             clock_only_binary_sha256=next((x.split()[0]
                                for x in (folder/'provenance.txt').read_text().splitlines()
                                if x.endswith('/build_clock_only/bin/athena')),'')))
    with (a.output/'collapse_clock_launches.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    summary=[]
    for cohort,(method,_,nodes) in COHORTS.items():
        group=[r for r in rows if r['cohort']==cohort]
        item=dict(cohort=cohort,method=method,node_allocation=nodes,
                  launches=len(group),accepted=sum(r['status'].startswith('PASS') for r in group))
        for key in ['first_solve_wall_sec','sum_linear_wall_sec',
                    'complete_process_wall_sec','slurm_step_maxrss_gib']:
            vals=[float(r[key]) for r in group if r[key]!='']
            for label,fn in [('median',statistics.median),('min',min),('max',max)]:
                item[f'{key}_{label}']=fn(vals) if vals else ''
        summary.append(item)
    with (a.output/'collapse_clock_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator='\n')
        w.writeheader();w.writerows(summary)
    for x in summary:print(x)


if __name__=='__main__':main()
