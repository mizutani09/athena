#!/usr/bin/env python3
"""Reduce new SQUID HD+FLD weak and fixed-SMR5 strong rank-zero receipts.

Run in the remote paper_port_20261224 directory after jobs finish. Incomplete
and failed allocations remain in new_runs.csv with empty timing fields.
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parent
RUN_FIELDS = ('series','job_id','nodes','ranks','status','start','end','node_count',
              'node_hosts','source_commit','src_tree','input_sha256','binary_sha256',
              'warmup_steps','timed_steps','rank0_step_seconds',
              'rank0_fld_solve_seconds','rank0_explicit_seconds','rank0_fld_fraction',
              'newton_iterations_median','newton_max_residual_max',
              'fgmres_calls_timed','fgmres_iterations_timed','fgmres_iterations_per_solve',
              'true_residual_max','final_time','final_mass','final_radiation_volume',
              'throughput_mzone_s_rank','failure_reason')
SUM_FIELDS = ('series','nodes','ranks','complete_runs','median_step_seconds',
              'q1_step_seconds','q3_step_seconds','weak_efficiency',
              'strong_speedup','strong_efficiency','median_throughput_mzone_s_rank',
              'q1_throughput_mzone_s_rank','q3_throughput_mzone_s_rank',
              'median_fld_solve_seconds','median_explicit_seconds',
              'max_true_residual','max_newton_residual','final_time_min',
              'final_time_max')
SOLVE = re.compile(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([\d.eE+-]+)')


def quartiles(values):
    values = list(values)
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, _, q3 = quantiles(values, n=4, method='inclusive')
    return median(values), q1, q3


def sha_map(path):
    result = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if len(line.split()) >= 2:
                sha, name = line.split(maxsplit=1)
                result[Path(name).name] = sha
    return result


def history(path):
    files = list(path.glob('*.hst'))
    if len(files) != 1:
        return '', '', ''
    lines = [line for line in files[0].read_text().splitlines()
             if line and not line.startswith('#')]
    if len(lines) < 2:
        return '', '', ''
    head = files[0].read_text().splitlines()[1]
    labels = re.findall(r'\[\d+\]=([^ ]+)', head)
    vals = [float(v) for v in lines[-1].split()]
    d = dict(zip(labels, vals))
    return (d.get('time',''), d.get('mass',''),
            d.get('Er_volume',d.get('Erad','')))


def one(directory, series):
    name = directory.name
    nodes = int(re.search(r'_n(\d+)_',name).group(1))
    job_id = re.search(r':(\d+)\.sqd$',name).group(1)
    ranks = 64*nodes
    run = directory/'run'
    status_file = directory/'complete.txt'
    status = status_file.read_text().strip() if status_file.exists() else 'INCOMPLETE'
    hashes = sha_map(directory/'input_binary.sha256')
    row = dict.fromkeys(RUN_FIELDS,'')
    hosts=sorted(set((directory/'nodefile.txt').read_text().splitlines())) \
        if (directory/'nodefile.txt').exists() else []
    row.update(series=series,job_id=job_id,nodes=nodes,ranks=ranks,status=status,
               start=(directory/'start.txt').read_text().strip() if (directory/'start.txt').exists() else '',
               end=((directory/'end.txt').read_text().strip() if (directory/'end.txt').exists()
                    else (run/'end.txt').read_text().strip() if (run/'end.txt').exists() else ''),
               node_count=len(hosts),node_hosts=';'.join(hosts),
               source_commit='54494e9ee31c8abf87e2a7b9429748516383dd5d',
               src_tree='62db17d416cd7f2e733b134d95f939a7c33746cf',
               input_sha256=hashes.get('athinput.hd_fld_weak64',hashes.get('athinput.smr5','')),
               binary_sha256=hashes.get('hd_fld',hashes.get('smr5','')),
               warmup_steps=1)
    if status != 'PASS':
        row['failure_reason']=status
        return row
    data=json.loads((run/'performance_rank0.json').read_text())
    expected=90 if series=='hd_fld_weak' else 10
    assert data['warmup']==1 and len(data['steps'])==expected, name
    logs=(run/'stdout.log').read_text()
    solves=[(int(i),float(v)) for i,v in SOLVE.findall(logs)]
    # This controlled problem has one FGMRES call in each cycle; exclude warm-up.
    assert len(solves)==expected+1,(name,len(solves))
    timed=solves[1:]
    wall=data['wall_seconds']/expected
    fld=data['seconds']['fld_solve']/expected
    explicit=data['seconds']['explicit_integrator']/expected
    final_time,mass,erad=history(run)
    row.update(timed_steps=expected,rank0_step_seconds=wall,
               rank0_fld_solve_seconds=fld,rank0_explicit_seconds=explicit,
               rank0_fld_fraction=fld/wall,
               newton_iterations_median=median(s['newton_iterations'] for s in data['steps']),
               newton_max_residual_max=max(s['newton_max'] for s in data['steps']),
               fgmres_calls_timed=len(timed),
               fgmres_iterations_timed=sum(i for i,_ in timed),
               fgmres_iterations_per_solve=sum(i for i,_ in timed)/len(timed),
               true_residual_max=max(v for _,v in timed),
               final_time=final_time,final_mass=mass,
               final_radiation_volume=erad,
               throughput_mzone_s_rank=64**3/wall/1e6 if series=='hd_fld_weak' else '')
    return row


def main():
    runs=[]
    for series,glob_pattern in (('hd_fld_weak','hd_fld_n*_0:*.sqd'),
                                ('smr5_strong','smr5_n*_0:*.sqd')):
        for directory in sorted(ROOT.glob(glob_pattern)):
            runs.append(one(directory,series))
    with (ROOT/'new_runs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=RUN_FIELDS,lineterminator='\n')
        writer.writeheader(); writer.writerows(runs)
    by=defaultdict(list)
    for r in runs:
        if r['status']=='PASS': by[(r['series'],int(r['nodes']))].append(r)
    summaries=[]
    for (series,nodes),records in sorted(by.items()):
        def nums(key): return [float(r[key]) for r in records if r[key]!='']
        t,q1,q3=quartiles(nums('rank0_step_seconds'))
        rate=nums('throughput_mzone_s_rank')
        rr=quartiles(rate) if rate else ('','','')
        base=quartiles(float(r['rank0_step_seconds']) for r in by[(series,1)])[0]
        summaries.append(dict(series=series,nodes=nodes,ranks=64*nodes,
                              complete_runs=len(records),median_step_seconds=t,
                              q1_step_seconds=q1,q3_step_seconds=q3,
                              weak_efficiency=base/t if series=='hd_fld_weak' else '',
                              strong_speedup=base/t if series=='smr5_strong' else '',
                              strong_efficiency=base/(nodes*t) if series=='smr5_strong' else '',
                              median_throughput_mzone_s_rank=rr[0],
                              q1_throughput_mzone_s_rank=rr[1],
                              q3_throughput_mzone_s_rank=rr[2],
                              median_fld_solve_seconds=median(nums('rank0_fld_solve_seconds')),
                              median_explicit_seconds=median(nums('rank0_explicit_seconds')),
                              max_true_residual=max(nums('true_residual_max')),
                              max_newton_residual=max(nums('newton_max_residual_max')),
                              final_time_min=min(nums('final_time')) if nums('final_time') else '',
                              final_time_max=max(nums('final_time')) if nums('final_time') else ''))
    with (ROOT/'new_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=SUM_FIELDS,lineterminator='\n')
        writer.writeheader(); writer.writerows(summaries)
    print('runs={} PASS={} summary={}'.format(len(runs),sum(r['status']=='PASS' for r in runs),len(summaries)))


if __name__=='__main__':main()
