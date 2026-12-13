#!/usr/bin/env python3
"""Pair solver-recorded coarse and fine integrated face flux ledgers."""
import csv
from collections import defaultdict
from pathlib import Path

root=Path('/home/kosuke/simulation/wor216_central_cube_20261213')
out=Path(__file__).resolve().parent/'results/central_cube_flux_20261213.csv'
rows=[]
for problem in ('constant','cube10','sharp_cube10'):
  for n in (32,64):
    for mode in ('current','littlepi','cellavg'):
      directory=root/f'main_{problem}_smr{n}_{mode}'
      if not (directory/'status.txt').exists(): continue
      cycles=defaultdict(list)
      for path in directory.glob('mpi-*.log'):
        for line in path.read_text().splitlines():
          if not line.startswith('[NR_INTERFACE_LEDGER]'): continue
          values=dict(piece.split('=',1) for piece in line.split()[1:] if '=' in piece)
          item={k:int(v) if k in ('cycle','stage','gid','level','rank') else float(v)
                for k,v in values.items()}
          cycles[item['cycle'],item['stage']].append(item)
      mismatch=[]
      for (cycle,stage),blocks in sorted(cycles.items()):
        for coarse in blocks:
          for axis in (1,2,3):
            for side in (0,1):
              face=coarse[f'x{axis}'+('min' if side==0 else 'max')]
              fine=[b for b in blocks if b['level']==coarse['level']+1
                    and abs(b[f'x{axis}'+('max' if side==0 else 'min')]-face)<1e-12
                    and all(b[f'x{a}min']>=coarse[f'x{a}min']-1e-12
                            and b[f'x{a}max']<=coarse[f'x{a}max']+1e-12
                            for a in (1,2,3) if a!=axis)]
              if not fine: continue
              if len(fine)!=4: raise ValueError((problem,n,mode,cycle,coarse['gid'],axis,side,len(fine)))
              ch='xyz'[axis-1]
              direction='minus' if side==0 else 'plus'
              opposite='plus' if side==0 else 'minus'
              cf=coarse[f'{ch}{direction}_delta']
              ff=sum(b[f'{ch}{opposite}_delta'] for b in fine)
              mismatch.append((abs(cf+ff),abs(cf+ff)/max(abs(cf),abs(ff),1e-30)))
      if not mismatch: raise ValueError((problem,n,mode,'no flux pairs'))
      rows.append(dict(problem=problem,root_N=n,mode=mode,pairs=len(mismatch),
                       max_absolute_mismatch=max(x for x,r in mismatch),
                       max_relative_mismatch=max(r for x,r in mismatch)))
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
  w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
for row in rows: print(row)
