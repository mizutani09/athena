#!/usr/bin/env python3
"""Reduce five paired one-step uniform solver repeats without diagnostic timers."""
import argparse
import csv
import json
import re
import statistics
from pathlib import Path


def rss_mib(text):
    if text.endswith('K'): return float(text[:-1])/1024
    if text.endswith('M'): return float(text[:-1])
    if text.endswith('G'): return float(text[:-1])*1024
    return float('nan')


def fields(line):
    return dict(re.findall(r'(\w+)=([^\s]+)',line))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    sacct={}
    for line in (a.run/'sacct_steps.csv').read_text().splitlines():
        values=line.split('|')
        if len(values)>=4 and re.fullmatch(r'\d+\.\d+',values[0]):
            sacct[int(values[0].split('.')[1])]=rss_mib(values[3])
    rows=[]
    for repeat in range(1,6):
        for method_idx,method in enumerate(('fgmres_none','fgmres_mg','mg')):
            case=a.run/f'{repeat}_{method}'
            if not (case/'complete.txt').exists(): raise RuntimeError(f'incomplete {case}')
            perf=[json.loads(f.read_text()) for f in
                  (case/'output').glob('performance_rank*.json')]
            if len(perf)!=8 or any(len(r['steps'])!=1 for r in perf):
                raise RuntimeError(f'bad rank timing {case}')
            log=(case/'stdout.log').read_text().splitlines()
            linear=[fields(line) for line in log if line.startswith('[LINEAR_FGMRES]')]
            nr=[fields(line) for line in log if line.startswith('[NR] status=converged')]
            if len(nr)!=1 or nr[0]['status']!='converged':
                raise RuntimeError(f'nonconverged {case}')
            if method!='mg' and (len(linear)!=3 or any(
                    float(x['relative_residual'])>float(x['target']) for x in linear)):
                raise RuntimeError(f'nonconverged FGMRES {case}')
            first_linear=int(linear[0]['iterations']) if linear else -1
            row=dict(repeat=repeat,method=method,
                     wall_max_rank_s=max(r['wall_seconds'] for r in perf),
                     fld_solve_max_rank_s=max(r['seconds']['fld_solve'] for r in perf),
                     fld_solve_mean_rank_s=statistics.mean(r['seconds']['fld_solve'] for r in perf),
                     slurm_step_maxrss_mib=sacct.get((repeat-1)*3+method_idx,float('nan')),
                     newton_iterations=int(nr[0]['iterations']),
                     first_linear_iterations=first_linear,
                     all_fgmres_iterations=sum(int(x['iterations']) for x in linear),
                     fgmres_solves=len(linear),
                     max_true_linear_residual=max((float(x['relative_residual']) for x in linear),default=float('nan')),
                     max_nonlinear_l2=float(nr[0]['final_l2']),
                     max_nonlinear_max=float(nr[0]['final_max']))
            rows.append(row)
    with (a.out/'wor221_perf_repeats.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for method in ('fgmres_none','fgmres_mg','mg'):
        selected=[r for r in rows if r['method']==method]
        def stats(key):
            v=[r[key] for r in selected]
            return statistics.median(v),min(v),max(v)
        wall=stats('wall_max_rank_s');solve=stats('fld_solve_max_rank_s')
        memory=stats('slurm_step_maxrss_mib')
        summary.append(dict(method=method,runs=len(selected),
                            wall_median_s=wall[0],wall_min_s=wall[1],wall_max_s=wall[2],
                            fld_solve_median_s=solve[0],fld_solve_min_s=solve[1],
                            fld_solve_max_s=solve[2],
                            slurm_maxrss_median_mib=memory[0],
                            newton_iterations=selected[0]['newton_iterations'],
                            first_linear_iterations=selected[0]['first_linear_iterations']))
    with (a.out/'wor221_perf_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    for row in summary:print(row)


if __name__=='__main__':main()
