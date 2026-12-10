#!/usr/bin/env python3
"""Summarize rotation orbits, convergence, and on/off comparisons."""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
from collections import defaultdict


def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def write(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)


def cls(row):
    mode=tuple(int(row[f'mode_n{i}']) for i in (1,2,3))
    box=tuple(float(row[f'length{i}']) for i in (1,2,3))
    angle='axis' if sum(bool(v) for v in mode)==1 else 'tilted_29p745'
    if row['kind']=='uniform':return angle,'uniform'
    j=int(row['slab_normal'])-1
    if mode[j]==0:return angle,'inactive_normal'
    if angle=='axis':return angle,'wave_normal'
    return angle,'secondary_normal' if box[j]>1 else 'primary_normal'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--orbits',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=read(a.summary);orbits=read(a.orbits)
    grouped=defaultdict(list)
    for row in rows:
        angle,role=cls(row)
        grouped[(angle,role,row['kind'],int(row['root_n']))].append(row)
    table=[]
    for (angle,role,kind,n),items in sorted(grouped.items()):
        errors=[float(r['L1']) for r in items]
        table.append({'angle_family':angle,'slab_role':role,'kind':kind,'root_n':n,
             'orientation_count':len(items),'L1_mean':sum(errors)/len(errors),
             'L1_min':min(errors),'L1_max':max(errors),
             'max_newton_iterations':max(int(r['max_newton_iterations']) for r in items),
             'max_energy_relative_drift':max(float(r['max_energy_relative_drift']) for r in items),
             'max_patch_mismatch_over_DAk':max((float(r['max_patch_mismatch_over_DAk'])
                  for r in items if r['max_patch_mismatch_over_DAk']),default=0.)})
    write(a.out/'orbit_error_summary.csv',table)
    orders=[]
    for angle,role,kind in sorted(set((r['angle_family'],r['slab_role'],r['kind']) for r in table)):
        series=sorted((r for r in table if (r['angle_family'],r['slab_role'],r['kind'])==(angle,role,kind)),
                      key=lambda r:r['root_n'])
        for prev,next_ in zip(series,series[1:]):
            n1,n2=prev['root_n'],next_['root_n']
            if n2!=2*n1:continue
            y1,y2=prev['L1_mean'],next_['L1_mean']
            orders.append({'angle_family':angle,'slab_role':role,'kind':kind,
                'root_n_1':n1,'root_n_2':n2,'finest_n_1':2*n1,'finest_n_2':2*n2,
                'L1_1':y1,'L1_2':y2,'observed_order':math.log(y1/y2,2),
                'orientations_1':prev['orientation_count'],
                'orientations_2':next_['orientation_count']})
    write(a.out/'convergence_orders.csv',orders)
    comparisons=[]
    by={}
    for r in rows:
        key=tuple(r[f'mode_n{i}'] for i in (1,2,3))+tuple(r[f'length{i}'] for i in (1,2,3))+(r['root_n'],r['slab_normal'])
        by.setdefault(key,{})[r['kind']]=r
    for key,variants in sorted(by.items()):
        if 'smr_on' not in variants or 'smr_off' not in variants:continue
        on,off=variants['smr_on'],variants['smr_off']
        angle,role=cls(on)
        comparisons.append({'mode':on['mode'],'lengths':str(tuple(on[f'length{i}'] for i in (1,2,3))),
            'root_n':on['root_n'],'slab_normal':on['slab_normal'],'angle_family':angle,
            'slab_role':role,'L1_on':on['L1'],'L1_off':off['L1'],
            'off_over_on':float(off['L1'])/float(on['L1']),
            'normal_flux_on_over_DAk':on['subface_abs_mean_over_DAk'],
            'normal_flux_off_over_DAk':off['subface_abs_mean_over_DAk']})
    write(a.out/'on_off_comparisons.csv',comparisons)
    quality=[]
    for r in rows:
        tests={
            'initial_cell_average':float(r['initial_max_error'])<1e-12,
            'positive_radiation':float(r['min_Er'])>0,
            'energy_conservation':float(r['max_energy_relative_drift'])<1e-12,
            'shared_face_conservation':(not r['max_patch_mismatch_over_DAk'])
                 or float(r['max_patch_mismatch_over_DAk'])<1e-11,
            'nonlinear_convergence':int(r['newton_solves'])==12
                 and float(r['max_nonlinear_l2'])<1e-10,
            'linear_convergence':int(r['fgmres_solves'])==12
                 and float(r['max_fgmres_relative_residual'])<1e-10,
        }
        quality.append({'run_name':r['run_name'],'root_n':r['root_n'],
            'kind':r['kind'],'all_pass':all(tests.values()),
            **tests,'run_path':r['run_path']})
    write(a.out/'quality_gate.csv',quality)
    max_sym=max((float(r['max_rotated_field_difference']) for r in orbits),default=float('nan'))
    print('runs',len(rows),'orbits',len(orbits),'max_rotated_difference',max_sym)
    print('max_energy_drift',max(float(r['max_energy_relative_drift']) for r in rows))
    print('max_face_mismatch',max(float(r['max_patch_mismatch_over_DAk'])
          for r in rows if r['max_patch_mismatch_over_DAk']))
    print('quality_pass',sum(r['all_pass'] for r in quality),'/',len(quality))
    for r in orders:print(r['angle_family'],r['slab_role'],r['kind'],r['root_n_1'],r['root_n_2'],f"p={r['observed_order']:.4f}")

if __name__=='__main__':main()
