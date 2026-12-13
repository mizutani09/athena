#!/usr/bin/env python3
"""Summarize Gaussian-location scan, including failed runs and guard use."""
import csv
import argparse
import re
import sys
from pathlib import Path

import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from analyze_central_cube_20261213 import metrics, snapshot, solver, uniform
from diagnose_central_cube_ghost_20261213 import ghost_rows

parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,
    default=Path('/home/kosuke/simulation/wor216_guard_periodic_20261213'))
parser.add_argument('--inputs',type=Path,
    default=here/'inputs/guard_gaussian_periodic_20261213')
parser.add_argument('--output',type=Path,
    default=here/'results/guard_gaussian_periodic_scan_20261213.csv')
args=parser.parse_args()
root=args.root
out=args.output
rows=[]
for width in ('02','04'):
  inputs=sorted(args.inputs.glob(f'*_w{width}.in'))
  for input_path in inputs:
    tag=input_path.stem
    inp=input_path.read_text()
    center=[float(re.search(rf'gaussian_center_{a} = ([0-9.]+)',inp).group(1))
            for a in 'xyz']
    width_value=float(re.search(r'pulse_width = ([0-9.]+)',inp).group(1))
    refdir=root/f'scan_{width}_{tag}_uniform64'
    if not (refdir/'status.txt').exists(): continue
    reference=uniform(snapshot(refdir,-1)) if 'returncode=0' in (refdir/'status.txt').read_text() else None
    initial_ref=uniform(snapshot(refdir,0)) if reference is not None else None
    initial_dir=root/f'scan_{width}_{tag}_current'
    initial=ghost_rows(snapshot(initial_dir,0),32) if (initial_dir/'status.txt').exists() else []
    high=np.array([r['quadratic_ghost'] for r in initial])
    minimum=np.array([min(r['C_t'],r['F0']) for r in initial])
    guard_fallback=((minimum<=0)|(~np.isfinite(high))|(high<.1*minimum))
    for mode in ('current','high','guard','uniform64'):
      directory=root/f'scan_{width}_{tag}_{mode}'
      status=directory/'status.txt'
      if not status.exists(): continue
      rc=int(status.read_text().split('=')[1])
      runlog=(directory/'run.log').read_text()
      fatal=re.search(r'what\(\):\s+### FATAL ERROR in ([^\n]+)\n([^\n]+)',runlog)
      timefile=directory/'time.txt'
      wall=re.search(r'wall_seconds=([0-9.]+)',timefile.read_text()) if timefile.exists() else None
      row=dict(case=tag,kind=tag.split('_w')[0],width=width_value,
               center_x=center[0],center_y=center[1],center_z=center[2],
               mode=mode,returncode=rc,
               failure=('; '.join(fatal.groups()) if fatal else ''),
               wall_seconds=float(wall.group(1)) if wall else np.nan,
               initial_high_ghost_min=float(high.min()) if len(high) else np.nan,
               initial_guard_fallback_faces=int(guard_fallback.sum()),
               initial_interface_subfaces=len(initial))
      if rc==0:
        if mode!='uniform64' and reference is not None:
          row.update(metrics(snapshot(directory,-1),reference))
          row['initial_Linf']=metrics(snapshot(directory,0),initial_ref)['Linf']
        row.update(solver(directory))
      rows.append(row)
if not rows: raise ValueError('no completed scan cases')
keys=list(dict.fromkeys(k for r in rows for k in r))
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
  w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows(rows)
print('rows',len(rows),'cases',len(set(r['case'] for r in rows)))
for mode in ('current','high','guard','uniform64'):
  subset=[r for r in rows if r['mode']==mode]
  print(mode,'success',sum(r['returncode']==0 for r in subset),'total',len(subset))
