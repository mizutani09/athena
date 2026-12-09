#!/usr/bin/env python3
"""Summarize fixed-mesh SMR strong-scaling receipts; reject incomplete runs."""
import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def keyvals(line):
    return dict(re.findall(r'(\w+)=([^\s]+)', line))


def mesh_info(path):
    text=path.read_text()
    total=int(re.search(r'Total number of MeshBlocks = (\d+)',text).group(1))
    levels=[(int(a),int(b)) for a,b in re.findall(
        r'Physical level = (\d+) .*?: (\d+) MeshBlocks',text)]
    per_rank=[int(v) for v in re.findall(r'Rank = \d+: (\d+) MeshBlocks',text)]
    if sum(v for _,v in levels)!=total or sum(per_rank)!=total:
        raise RuntimeError(f'mesh block accounting inconsistent: {path}')
    return total,levels,per_rank


def read_repeat(path,nranks,nr_threshold):
    if not (path/'complete.txt').exists():
        raise RuntimeError(f'incomplete repeat: {path}')
    files=list(path.glob('performance_rank*.json'))
    resources=list(path.glob('resources_rank*.txt'))
    if len(files)!=nranks or len(resources)!=nranks:
        raise RuntimeError(f'missing rank receipt: {path}')
    perf=[json.loads(f.read_text()) for f in files]
    steps={len(v['steps']) for v in perf}
    if steps!={10}:
        raise RuntimeError(f'expected 10 timed steps: {steps}')
    cells={tuple(s['global_cells'] for s in v['steps']) for v in perf}
    dt_sequences={tuple(s['dt'] for s in v['steps']) for v in perf}
    if len(cells)!=1:
        raise RuntimeError(f'global cell count mismatch: {path}')
    if len(dt_sequences)!=1:
        raise RuntimeError(f'timestep sequence mismatch between ranks: {path}')
    rss=[]
    for f in resources:
        v=re.search(r'maxrss_kb=(\d+)',f.read_text())
        if not v:raise RuntimeError(f'missing RSS: {f}')
        rss.append(int(v.group(1))/1024)
    log=(path/'stdout.log').read_text()
    final=re.search(r'^time=([^\s]+) cycle=11$',log,re.MULTILINE)
    if not final:
        raise RuntimeError(f'missing final physical time: {path}')
    newton=[keyvals(line) for line in log.splitlines()
            if line.startswith('[NR] status=converged')]
    linear=[keyvals(line) for line in log.splitlines()
            if line.startswith('[LINEAR_FGMRES]')]
    if not newton or not linear or any(
        float(v['relative_residual'])>float(v['target']) for v in linear):
        raise RuntimeError(f'solver convergence failed: {path}')
    if any(float(v['final_max'])>nr_threshold for v in newton):
        raise RuntimeError(f'nonlinear convergence failed: {path}')
    wall=[v['wall_seconds'] for v in perf]
    solve=[v['seconds']['fld_solve'] for v in perf]
    return dict(timed_steps=10,global_cells=next(iter(cells))[0],
                final_physical_time=float(final.group(1)),
                first_timed_dt=next(iter(dt_sequences))[0],
                wall_s_per_step=max(wall)/10,
                rank_mean_wall_s_per_step=statistics.mean(wall)/10,
                fld_solve_s_per_step_max_rank=max(solve)/10,
                max_rank_implicit_fraction=max(s/w for s,w in zip(solve,wall)),
                peak_rss_mib_per_rank=max(rss),
                median_rss_mib_per_rank=statistics.median(rss),
                newton_iterations_per_step=sum(int(v['iterations']) for v in newton)/11,
                fgmres_iterations_per_step=sum(int(v['iterations']) for v in linear)/11,
                mg_vcycles_per_step=sum(int(v['iterations'])*int(v['mg_vcycles'])
                                        for v in linear)/11,
                max_true_linear_residual=max(float(v['relative_residual'])
                                             for v in linear),
                max_nonlinear_residual=max(float(v['final_max']) for v in newton))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--prefix',default='wor223_smr5_diff_strong')
    p.add_argument('--nr-threshold',type=float,default=1e-10)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[];groups={}
    for nodes in (1,2,5):
        paths=list(a.root.glob(f'{a.prefix}_n{nodes}_job*'))
        if len(paths)!=1:raise RuntimeError(f'expected one job for {nodes} nodes: {paths}')
        path=paths[0]
        if not (path/'complete.txt').exists():raise RuntimeError(f'incomplete job: {path}')
        total,levels,per_rank=mesh_info(path/'mesh_structure_stdout.log')
        if len(per_rank)!=112*nodes:raise RuntimeError('mesh rank count mismatch')
        for rep in (1,2,3):
            values=read_repeat(path/f'repeat{rep}',112*nodes,a.nr_threshold)
            row=dict(nodes=nodes,ranks=112*nodes,repeat=rep,job_id=path.name,
                     meshblocks=total,levels=json.dumps(levels),
                     min_blocks_per_rank=min(per_rank),
                     max_blocks_per_rank=max(per_rank),
                     **values)
            rows.append(row)
        groups[nodes]=[r for r in rows if r['nodes']==nodes]
    if len({r['meshblocks'] for r in rows})!=1 or len({r['global_cells'] for r in rows})!=1:
        raise RuntimeError('not a fixed mesh')
    if not all(math.isclose(r['final_physical_time'],rows[0]['final_physical_time'],
                            rel_tol=1e-12,abs_tol=0) for r in rows):
        raise RuntimeError('physical end time differs between runs')
    with (a.out/'wor223_smr5_diffusion_strong_repeats.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    base=statistics.median(r['wall_s_per_step'] for r in groups[1])
    base_times=[r['wall_s_per_step'] for r in groups[1]]
    summary=[]
    for nodes,group in groups.items():
        times=[r['wall_s_per_step'] for r in group]
        mid=statistics.median(times)
        eff_min=1.0 if nodes==1 else min(base_times)/(nodes*max(times))
        eff_max=1.0 if nodes==1 else max(base_times)/(nodes*min(times))
        summary.append(dict(nodes=nodes,ranks=112*nodes,meshblocks=group[0]['meshblocks'],
                            global_cells=group[0]['global_cells'],
                            final_physical_time=group[0]['final_physical_time'],
                            median_wall_s_per_step=mid,min_wall_s_per_step=min(times),
                            max_wall_s_per_step=max(times),speedup=base/mid,
                            strong_scaling_efficiency=base/(nodes*mid),
                            efficiency_range_min=eff_min,efficiency_range_max=eff_max,
                            peak_rss_mib_per_rank=max(r['peak_rss_mib_per_rank'] for r in group),
                            median_implicit_fraction=statistics.median(
                                r['max_rank_implicit_fraction'] for r in group),
                            median_fgmres_iterations_per_step=statistics.median(
                                r['fgmres_iterations_per_step'] for r in group)))
    with (a.out/'wor223_smr5_diffusion_strong_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    plt.rcParams.update({'font.family':'serif','font.size':20,'axes.labelsize':25,
                         'xtick.labelsize':20,'ytick.labelsize':20,
                         'axes.linewidth':1.2,'lines.linewidth':2})
    fig,ax=plt.subplots(figsize=(7.5,6),constrained_layout=True)
    x=[r['nodes'] for r in summary];y=[r['strong_scaling_efficiency'] for r in summary]
    low=[v-r['efficiency_range_min'] for v,r in zip(y,summary)]
    high=[r['efficiency_range_max']-v for v,r in zip(y,summary)]
    ax.errorbar(x,y,yerr=[low,high],fmt='o-',capsize=4,
                label='Fixed-SMR diffusion, measured range')
    ax.axhline(1,color='0.5',lw=1,ls='--')
    ax.set(xlabel='XD2000 nodes',ylabel='Strong scaling efficiency',xticks=x,
           ylim=(0.75,max(1.3,max(r['efficiency_range_max'] for r in summary)*1.05)))
    ax.legend(frameon=False,fontsize=15)
    fig.savefig(a.out/'wor223_smr5_diffusion_strong_efficiency.pdf')
    fig.savefig(a.out/'wor223_smr5_diffusion_strong_efficiency.png',dpi=150)
    for row in summary:print(row)


if __name__=='__main__':main()
