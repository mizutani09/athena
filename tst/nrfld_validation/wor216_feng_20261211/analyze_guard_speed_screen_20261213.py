#!/usr/bin/env python3
"""Analyze short paired guard and MG speed screens; retain numerical checks."""
import csv
import json
import re
import statistics
from pathlib import Path

import h5py
import numpy as np

from analyze_central_cube_20261213 import metrics,snapshot,solver,uniform

here=Path(__file__).resolve().parent
root=Path('/home/kosuke/simulation/wor216_guard_speed_20261213')
old=Path('/home/kosuke/simulation/wor216_central_cube_20261213')
smooth_ref=uniform(snapshot(old/'main_cube10_uniform128_uniform',-1))
pulse_ref=uniform(snapshot(old/'main_sharp_cube10_uniform128_uniform',-1))

def max_er_delta(a,b):
    with h5py.File(snapshot(a,-1)) as ha,h5py.File(snapshot(b,-1)) as hb:
        if not np.array_equal(ha['LogicalLocations'][:],hb['LogicalLocations'][:]):
            raise ValueError(('mesh mismatch',a,b))
        return float(np.max(np.abs(ha['user_out_var'][0]-hb['user_out_var'][0])))

rows=[]
for kind,modes,repeats,reference,baseline in (
    ('screen',('base','opt_control','cache','face','both'),3,smooth_ref,'base'),
    ('mg',('h0_mg22','h1_mg22','h1_mg11','h1_mg33','h0_mg11'),2,pulse_ref,'h0_mg22'),
    ('mg_smooth',('mg22','mg11'),3,smooth_ref,'mg22')):
    for rep in range(1,repeats+1):
        base=root/f'{kind}_{rep}_{baseline}'
        for mode in modes:
            d=root/f'{kind}_{rep}_{mode}'
            if not (d/'status.txt').exists(): continue
            raw_status=(d/'status.txt').read_text().strip()
            status=int(raw_status.split('=')[1]) if raw_status.startswith('returncode=') else -1
            row=dict(kind=kind,repeat=rep,mode=mode,returncode=status,
                     failure='' if status==0 else raw_status)
            if status==0:
                profiles=[json.loads(p.read_text()) for p in sorted(d.glob('performance_rank*.json'))]
                if len(profiles)!=112: raise ValueError((d,len(profiles)))
                nstep=len(profiles[0]['steps'])
                if any(len(p['steps'])!=nstep for p in profiles): raise ValueError(d)
                wall=[p['wall_seconds']/nstep for p in profiles]
                compute=[(p['wall_seconds']-p['seconds']['output'])/nstep
                         for p in profiles]
                fld=[p['seconds']['fld_solve']/nstep for p in profiles]
                row.update(timed_steps=nstep,max_rank_wall_step=max(wall),
                    max_rank_compute_step=max(compute),
                    median_rank_wall_step=statistics.median(wall),
                    max_rank_fld_step=max(fld),
                    fld_fraction_max_rank=max(fld)/max(wall),
                    max_rank_explicit_step=max(p['seconds']['explicit_integrator']/nstep
                                               for p in profiles))
                row.update(metrics(snapshot(d,-1),reference))
                row.update(solver(d))
                row['max_abs_Er_delta_from_rep_baseline']=max_er_delta(d,base)
                row['binary_sha256']=re.findall(r'^([0-9a-f]{64})\s+\S*bin/athena$',
                                                (d/'hashes.txt').read_text(),re.M)[0]
            rows.append(row)
out=here/'results/guard_speed_screen_20261213.csv'
keys=list(dict.fromkeys(k for r in rows for k in r))
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
    writer=csv.DictWriter(f,keys,lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
for kind in ('screen','mg','mg_smooth'):
    print(kind)
    for mode in sorted({r['mode'] for r in rows if r['kind']==kind}):
        subset=[r for r in rows if r['kind']==kind and r['mode']==mode and r['returncode']==0]
        if not subset: continue
        print(mode,'runs',len(subset),
              'wall_step_median',statistics.median(r['max_rank_wall_step'] for r in subset),
              'FGMRES',sorted({r['fgmres_iterations'] for r in subset}),
              'Er_delta_max',max(r['max_abs_Er_delta_from_rep_baseline'] for r in subset))
