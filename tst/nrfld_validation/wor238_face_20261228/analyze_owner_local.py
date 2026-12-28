#!/usr/bin/env python3
"""Verify that owner-synchronized ghosts reproduce full reconstruction."""
import csv
import glob
from pathlib import Path

import numpy as np

from analyze_oblique import read_full, write_csv

base=Path(__file__).resolve().parent
rows=[]


def compare_face_dirs(label, left, right):
    for kind, fields in (
        ('face', ('lambda_L','lambda_R','zeta_L','zeta_R','Er_L','Er_R')),
        ('flux', ('mass','mom1','mom2','mom3','gas_total_energy',
                  'radiation_transport'))):
        files=sorted((left/'faces').glob(f'{kind}_gid*.csv'))
        if not files: raise RuntimeError(f'no {kind} CSV in {left}')
        sums={field:0.0 for field in fields}
        maxima={field:0.0 for field in fields}
        count=0
        for path in files:
            with path.open() as f, (right/'faces'/path.name).open() as g:
                a=list(csv.DictReader(f));b=list(csv.DictReader(g))
            if len(a)!=len(b): raise RuntimeError('face row count mismatch')
            for x,y in zip(a,b):
                for field in fields:
                    d=abs(float(x[field])-float(y[field]))
                    sums[field]+=d;maxima[field]=max(maxima[field],d)
                count+=1
        for field in fields:
            rows.append(dict(comparison=label,kind=kind,field=field,count=count,
                             L1=sums[field]/count,Linf=maxima[field]))


for layout in ('one','split','split8'):
    e4=base/'owner_ghost_ppm4_runs'/f'{layout}_E_owner_ghost'
    e3=base/'owner_ghost_ppm3_runs'/f'{layout}_E_owner_ghost'
    c4_face=base/'actual_frozen_ppm_runs'/f'{layout}_C'
    c4_flux=base/'actual_frozen_flux_runs'/f'{layout}_C'
    compare_face_dirs(f'{layout}:E_NGHOST3_vs_E_NGHOST4',e3,e4)
    # Earlier closure and flux probes were stored in separate directories.
    for kind, source in (('face',c4_face),('flux',c4_flux)):
        for p in (e4/'faces').glob(f'{kind}_gid*.csv'):
            if not (source/'faces'/p.name).exists():
                raise RuntimeError(f'missing C reference: {p.name}')
    # Reuse the general comparison by temporarily mapping only the C files.
    for kind,fields in (
        ('face',('lambda_L','lambda_R','zeta_L','zeta_R','Er_L','Er_R')),
        ('flux',('mass','mom1','mom2','mom3','gas_total_energy',
                 'radiation_transport'))):
        ref=c4_face if kind=='face' else c4_flux
        files=sorted((e4/'faces').glob(f'{kind}_gid*.csv'))
        sums={f:0.0 for f in fields};maxima={f:0.0 for f in fields};count=0
        for path in files:
            with path.open() as f,(ref/'faces'/path.name).open() as g:
                a=list(csv.DictReader(f));b=list(csv.DictReader(g))
            if len(a)!=len(b):raise RuntimeError('row count mismatch')
            for x,y in zip(a,b):
                for field in fields:
                    d=abs(float(x[field])-float(y[field]))
                    sums[field]+=d;maxima[field]=max(maxima[field],d)
                count+=1
        for field in fields:
            rows.append(dict(comparison=f'{layout}:E_NGHOST4_vs_C_NGHOST4',
                             kind=kind,field=field,count=count,
                             L1=sums[field]/count,Linf=maxima[field]))

for layout in ('one','split','split8'):
    e=base/'owner_ghost_plm2_runs'/f'{layout}_E_owner_ghost'/'faces'
    c=base/'actual_frozen_runs'/f'{layout}_C'/'faces'
    fields=('lambda_L','lambda_R','zeta_L','zeta_R','Er_L','Er_R')
    maxima={f:0.0 for f in fields};sums={f:0.0 for f in fields};count=0
    for ep in sorted(e.glob('face_gid*.csv')):
        with ep.open() as f,(c/ep.name).open() as g:
            left=list(csv.DictReader(f));right=list(csv.DictReader(g))
        if len(left)!=len(right):raise RuntimeError('PLM row count mismatch')
        for a,b in zip(left,right):
            for field in fields:
                d=abs(float(a[field])-float(b[field]))
                sums[field]+=d;maxima[field]=max(maxima[field],d)
            count+=1
    for field in fields:
        rows.append(dict(comparison=f'{layout}:E_PLM_NGHOST2_vs_C_NGHOST3',
                         kind='face',field=field,count=count,
                         L1=sums[field]/count,Linf=maxima[field]))

for layout in ('block16','block8'):
    e=base/'owner_evolved_oblique_runs'/f'{layout}_E_owner_ghost'
    c=base/'evolved_oblique_short_runs'/f'{layout}_C'
    ep=sorted(glob.glob(str(e/'*.uov_x_final.*.athdf')))[-1]
    cp=sorted(glob.glob(str(c/'*.uov_x_final.*.athdf')))[-1]
    te,_,a=read_full(ep);tc,_,b=read_full(cp)
    if te!=tc:raise RuntimeError('time mismatch')
    for field in a:
        delta=np.abs(a[field]-b[field])
        rows.append(dict(comparison=f'{layout}:E_NGHOST3_vs_C_NGHOST4',
                         kind='evolved',field=field,count=delta.size,
                         L1=float(delta.mean()),Linf=float(delta.max())))

write_csv(base/'owner_local_summary.csv',rows)
print('rows',len(rows),'maximum difference',max(r['Linf'] for r in rows))
