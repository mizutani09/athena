#!/usr/bin/env python3
"""Pair solver-recorded integrated coarse/fine face fluxes in guard pilot."""
import csv
from collections import defaultdict
from pathlib import Path

base=Path('/home/kosuke/simulation')
dirs={'current':base/'wor216_guard_current_ledger_20261213',
      'guard':base/'wor216_guard_ledger_20261213'}
rows=[]
for mode,directory in dirs.items():
    cycles=defaultdict(list)
    for path in directory.glob('mpi-*.log'):
        for line in path.read_text().splitlines():
            if not line.startswith('[NR_INTERFACE_LEDGER]'): continue
            v=dict(piece.split('=',1) for piece in line.split()[1:] if '=' in piece)
            item={k:int(x) if k in ('cycle','stage','gid','level','rank') else float(x)
                  for k,x in v.items()}
            cycles[item['cycle'],item['stage']].append(item)
    mismatch=[]
    for blocks in cycles.values():
        for coarse in blocks:
            for axis in (1,2,3):
                for side in (0,1):
                    ch='xyz'[axis-1]
                    direction='minus' if side==0 else 'plus'
                    opposite='plus' if side==0 else 'minus'
                    face=coarse[f'x{axis}'+('min' if side==0 else 'max')]
                    fine=[b for b in blocks if b['level']==coarse['level']+1
                          and abs(b[f'x{axis}'+('max' if side==0 else 'min')]-face)<1e-12
                          and all(b[f'x{a}min']>=coarse[f'x{a}min']-1e-12
                                  and b[f'x{a}max']<=coarse[f'x{a}max']+1e-12
                                  for a in (1,2,3) if a!=axis)]
                    if not fine: continue
                    if len(fine)!=4: raise ValueError((mode,axis,coarse['gid'],len(fine)))
                    cf=coarse[f'{ch}{direction}_delta']
                    ff=sum(b[f'{ch}{opposite}_delta'] for b in fine)
                    mismatch.append((abs(cf+ff),max(abs(cf),abs(ff))))
    if not mismatch: raise ValueError((mode,'no interface pairs'))
    max_scale=max(s for x,s in mismatch)
    rows.append(dict(mode=mode,pairs=len(mismatch),
                     max_absolute_mismatch=max(x for x,s in mismatch),
                     max_integrated_face_flux=max_scale,
                     mismatch_over_max_flux=max(x for x,s in mismatch)/max_scale,
                     mismatched_flux_l1_ratio=sum(x for x,s in mismatch)/sum(s for x,s in mismatch)))
out=Path(__file__).resolve().parent/'results/guard_flux_ledger_20261213.csv'
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
for row in rows: print(row)
