#!/usr/bin/env python3
"""Compare optimized and baseline binaries in four sharp 3-D Gaussian cases."""
import csv
from pathlib import Path

import h5py
import numpy as np

from analyze_central_cube_20261213 import metrics,snapshot,solver,uniform

here=Path(__file__).resolve().parent
root=Path('/home/kosuke/simulation/wor216_guard_speed_20261213')
old=Path('/home/kosuke/simulation/wor216_guard_periodic_20261213')
rows=[]
for case in ('face_in_w02','edge_on_w04','corner_in_w02','z_face_in_w04'):
    ref=uniform(snapshot(old/f'scan_{case[-2:]}_{case}_uniform64',-1))
    base=root/f'stress_{case}_base'
    for mode in ('base','both'):
        d=root/f'stress_{case}_{mode}'
        if not (d/'status.txt').exists(): continue
        row=dict(case=case,mode=mode,returncode=int((d/'status.txt').read_text().split('=')[1]))
        if row['returncode']==0:
            row.update(metrics(snapshot(d,-1),ref))
            row.update(solver(d))
            with h5py.File(snapshot(d,-1)) as h,h5py.File(snapshot(base,-1)) as b:
                row['max_abs_Er_delta_from_base']=float(np.max(
                    np.abs(h['user_out_var'][0]-b['user_out_var'][0])))
        rows.append(row)
out=here/'results/guard_speed_stress_20261213.csv'
keys=list(dict.fromkeys(k for row in rows for k in row))
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows(rows)
for row in rows:print(row['case'],row['mode'],row.get('L1'),row.get('max_abs_Er_delta_from_base'))
