#!/usr/bin/env python3
"""Compare saved initial Rosseland extinction cell values to N128 averages."""
import csv
import glob
import importlib.util
from pathlib import Path

import h5py
import numpy as np

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('ref',here/'analyze_highR_reference.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
root=Path('/home/kosuke/simulation/wor216_highR_varcoeff10_20261212')
with h5py.File(sorted((root/'uniform/n128').glob('*.fields.*.athdf'))[0]) as h:
    n=128
    reference=np.full((224,224,n),np.nan)
    for b in range(len(h['Levels'])):
        x,y,z=[round(float(h[f'x{i}f'][b,0])*n) for i in (1,2,3)]
        reference[z:z+8,y:y+8,x:x+8]=h['user_out_var'][2,b]
assert np.isfinite(reference).all()
cases={'uniform N32':root/'uniform/n32',
       'center cellavg Pi':root/'main/cellavg_pi',
       'outer cellavg Pi':Path('/home/kosuke/simulation/wor216_error_focus_20261212/cellavg_pi')}
rows=[]
for case,directory in cases.items():
    absum=volume=0.;maximum=0.
    with h5py.File(sorted(directory.glob('*.fields.*.athdf'))[0]) as h:
        for b in range(len(h['Levels'])):
            diff=np.asarray(h['user_out_var'][2,b])-ref.average_to_block(reference,128,h,b)
            widths=[float(h[f'x{i}f'][b,1]-h[f'x{i}f'][b,0]) for i in (1,2,3)]
            v=np.prod(widths)
            absum+=float(np.abs(diff).sum()*v)
            volume+=float(diff.size*v)
            maximum=max(maximum,float(np.abs(diff).max()))
    rows.append(dict(case=case,sigma_R_L1_vs_uniform_N128=absum/volume,
                     sigma_R_Linf_vs_uniform_N128=maximum))
out=here/'results/error_focus_coefficient_sampling_20261212.csv'
with out.open('w',newline='') as stream:
    writer=csv.DictWriter(stream,rows[0].keys(),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
for row in rows: print(row)
