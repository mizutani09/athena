#!/usr/bin/env python3
"""Summarize fixed-mesh SMR strong-scaling receipts; reject incomplete runs."""
import argparse
import csv
import json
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


def read_repeat(path,nranks):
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
    if len(cells)!=1:
        raise RuntimeError(f'global cell count mismatch: {path}')
    rss=[]
    for f in resources:
        v=re.search(r'maxrss_kb=(\d+)',f.read_text())
        if not v:raise RuntimeError(f'missing RSS: {f}')
        rss.append(int(v.group(1))/1024)
    log=(path/'stdout.log').read_text()
    newton=[keyvals(line) for line in log.splitlines()
            if line.startswith('[NR] status=converged')]
    linear=[keyvals(line) for line in log.splitlines()
            if line.startswith('[LINEAR_FGMRES]')]
    if not newton or not linear or any(
        float(v['relative_residual'])>float(v['target']) for v in linear):
        raise RuntimeError(f'solver convergence failed: {path}')
    if any(float(v['final_max'])>1e-8 for v in newton):
        raise RuntimeError(f'nonlinear convergence failed: {path}')
    wall=[v['wall_seconds'] for v in perf]
    solve=[v['seconds']['fld_solve'] for v in perf]
    return dict(timed_steps=10,global_cells=next(iter(cells))[0],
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
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[];groups={}
    for nodes in (1,2,5):
        paths=list(a.root.glob(f'wor223_smr5_strong_n{nodes}_job*'))
        if len(paths)!=1:raise RuntimeError(f'expected one job for {nodes} nodes: {paths}')
        path=paths[0]
        if not (path/'complete.txt').exists():raise RuntimeError(f'incomplete job: {path}')
        total,levels,per_rank=mesh_info(path/'mesh_structure_stdout.log')
        if len(per_rank)!=112*nodes:raise RuntimeError('mesh rank count mismatch')
        for rep in (1,2,3):
            values=read_repeat(path/f'repeat{rep}',112*nodes)
            row=dict(nodes=nodes,ranks=112*nodes,repeat=rep,job_id=path.name,
                     meshblocks=total,levels=json.dumps(levels),
                     min_blocks_per_rank=min(per_rank),
                     max_blocks_per_rank=max(per_rank),
                     **values)
            rows.append(row)
        groups[nodes]=[r for r in rows if r['nodes']==nodes]
    if len({r['meshblocks'] for r in rows})!=1 or len({r['global_cells'] for r in rows})!=1:
        raise RuntimeError('not a fixed mesh')
    with (a.out/'wor223_smr5_strong_repeats.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    base=statistics.median(r['wall_s_per_step'] for r in groups[1])
    summary=[]
    for nodes,group in groups.items():
        times=[r['wall_s_per_step'] for r in group]
        mid=statistics.median(times)
        summary.append(dict(nodes=nodes,ranks=112*nodes,meshblocks=group[0]['meshblocks'],
                            global_cells=group[0]['global_cells'],
                            median_wall_s_per_step=mid,min_wall_s_per_step=min(times),
                            max_wall_s_per_step=max(times),speedup=base/mid,
                            strong_scaling_efficiency=base/(nodes*mid),
                            peak_rss_mib_per_rank=max(r['peak_rss_mib_per_rank'] for r in group),
                            median_implicit_fraction=statistics.median(
                                r['max_rank_implicit_fraction'] for r in group),
                            median_fgmres_iterations_per_step=statistics.median(
                                r['fgmres_iterations_per_step'] for r in group)))
    with (a.out/'wor223_smr5_strong_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    plt.rcParams.update({'font.family':'serif','font.size':20,'axes.labelsize':25,
                         'xtick.labelsize':20,'ytick.labelsize':20,
                         'axes.linewidth':1.2,'lines.linewidth':2})
    fig,ax=plt.subplots(figsize=(7.5,6),constrained_layout=True)
    x=[r['nodes'] for r in summary];y=[r['strong_scaling_efficiency'] for r in summary]
    ax.plot(x,y,'o-',label='Fixed SMR, measured')
    ax.axhline(1,color='0.5',lw=1,ls='--')
    ax.set(xlabel='XD2000 nodes',ylabel='Strong scaling efficiency',xticks=x,
           ylim=(0,max(1.05,max(y)*1.08)))
    ax.legend(frameon=False,fontsize=15)
    fig.savefig(a.out/'wor223_smr5_strong_efficiency.pdf')
    for row in summary:print(row)


if __name__=='__main__':main()
