#!/usr/bin/env python3
"""Numerical quality, role-wise error and convergence for 3-D Fourier modes."""
from __future__ import annotations
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def read(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def role(row):
    if row['kind']=='uniform':return 'uniform'
    normal=int(row['slab_normal'])
    return 'primary_normal' if float(row[f'length{normal}'])==1. else 'transverse_normal'


def key(row):
    return (tuple(int(row[f'mode_n{i}']) for i in (1,2,3)),
            tuple(float(row[f'length{i}']) for i in (1,2,3)),
            int(row['root_n']),int(row['slab_normal']))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--orbits',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--require-full',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=read(a.summary);orbits=read(a.orbits)
    counts={n:sum(int(r['root_n'])==n for r in rows) for n in (32,64,128)}
    if a.require_full and (counts[32]!=84 or counts[64]!=84):
        raise ValueError(f'incomplete N=32/64 matrix: {counts}')
    if len({r['source_tree'] for r in rows})!=1:
        raise ValueError('source trees differ')
    for r in rows:
        if sum(int(r[f'mode_n{i}'])!=0 for i in (1,2,3))!=3:
            raise ValueError(f'non-3D mode: {r["run_name"]}')
        if sorted(float(r[f'length{i}']) for i in (1,2,3))!=[1.,1.75,1.75]:
            raise ValueError(f'wrong box: {r["run_name"]}')
    quality=[]
    for r in rows:
        tests={
            'initial_cell_average':float(r['initial_max_error'])<1e-12,
            'positive_radiation':float(r['min_Er'])>0,
            'energy_conservation':float(r['max_energy_relative_drift'])<1e-12,
            'shared_face_conservation':not r['max_patch_mismatch_over_DAk']
                or float(r['max_patch_mismatch_over_DAk'])<1e-11,
            'newton_convergence':int(r['newton_solves'])==12
                and float(r['max_nonlinear_l2'])<1e-10,
            'fgmres_convergence':int(r['fgmres_solves'])==12
                and float(r['max_fgmres_relative_residual'])<1e-10,
        }
        quality.append({'run_name':r['run_name'],'root_n':r['root_n'],
            'kind':r['kind'],'all_pass':all(tests.values()),**tests,
            'run_path':r['run_path']})
    write(a.out/'quality_gate.csv',quality)
    grouped=defaultdict(list)
    for r in rows:grouped[(int(r['root_n']),role(r),r['kind'])].append(r)
    errors=[]
    for (n,slab_role,kind),items in sorted(grouped.items()):
        values=[float(r['L1']) for r in items]
        errors.append({'root_n':n,'slab_role':slab_role,'kind':kind,
            'orientation_count':len(items),'L1_mean':sum(values)/len(values),
            'L1_min':min(values),'L1_max':max(values)})
    write(a.out/'role_errors.csv',errors)
    by={}
    for r in rows:by.setdefault(key(r),{})[r['kind']]=r
    comparisons=[]
    for k,variants in sorted(by.items()):
        if not all(x in variants for x in ('smr_on','smr_off')):continue
        on,off=variants['smr_on'],variants['smr_off']
        comparisons.append({'mode':str(k[0]),'lengths':str(k[1]),'root_n':k[2],
            'slab_normal':k[3],'slab_role':role(on),'L1_on':on['L1'],
            'L1_off':off['L1'],'off_over_on':float(off['L1'])/float(on['L1'])})
    write(a.out/'on_off_comparisons.csv',comparisons)
    orders=[]
    for slab_role,kind in sorted({(r['slab_role'],r['kind']) for r in errors}):
        series=sorted((r for r in errors if r['slab_role']==slab_role and r['kind']==kind),
                      key=lambda r:r['root_n'])
        for first,second in zip(series,series[1:]):
            if second['root_n']!=2*first['root_n']:continue
            orders.append({'slab_role':slab_role,'kind':kind,
                'root_n_1':first['root_n'],'root_n_2':second['root_n'],
                'L1_1':first['L1_mean'],'L1_2':second['L1_mean'],
                'order':math.log(first['L1_mean']/second['L1_mean'],2),
                'orientations_1':first['orientation_count'],
                'orientations_2':second['orientation_count']})
    write(a.out/'convergence_orders.csv',orders)
    max_overlap=max((float(r['max_rotated_field_difference']) for r in orbits),default=float('nan'))
    print('coverage',counts,'quality',sum(r['all_pass'] for r in quality),'/',len(quality),
          'max_rotated_field_difference',max_overlap)
    if a.require_full and (not all(r['all_pass'] for r in quality)
                           or not math.isfinite(max_overlap) or max_overlap>=1e-12):
        raise ValueError('numerical quality or rotation gate failed')


if __name__=='__main__':main()
