#!/usr/bin/env python3
"""Audit convergence, energy conservation and shared interface fluxes."""
from collections import defaultdict
import csv
import math
from pathlib import Path
import re
import numpy as np

here=Path(__file__).resolve().parent
output=here/'results'/'athena_cubic_sanity_20261212.csv'
runs=Path('/home/kosuke/simulation/wor216_highR_cubic_20261212/main')
cases=[('highR_'+mode,runs/mode) for mode in ('current','cellavg_pi','cubic')]
vroot=Path('/home/kosuke/simulation/wor216_cubic_varcoeff_20261212')
for contrast in (10,100):
    for mode in ('current','cubic'):
        d=vroot/f'contrast{contrast}'/mode
        if d.exists():cases.append((f'contrast{contrast}_{mode}',d))

def values(line):
    return dict(re.findall(r'([A-Za-z0-9_]+)=([^\s]+)',line))

def face_mismatch(directory):
    # The refined slab normal is x.  Pair each coarse face ledger with the
    # sum of its fine children using a coarse MeshBlock tangential footprint.
    pairs=defaultdict(lambda:[0.,0.])
    for path in directory.glob('face_rank_*.log'):
        for line in path.read_text().splitlines():
            if not line.startswith('[NR_INTERFACE_LEDGER]'):continue
            f=values(line)
            iy=math.floor(float(f['x2min'])/.25+1e-8)
            iz=math.floor(float(f['x3min'])/.25+1e-8)
            for face in (.25,.75):
                key=(int(f['cycle']),face,iy,iz)
                if abs(float(f['x1max'])-face)<1e-12:
                    pairs[key][0]+=float(f['xplus_delta'])
                if abs(float(f['x1min'])-face)<1e-12:
                    pairs[key][1]+=float(f['xminus_delta'])
    relevant=[p for p in pairs.values() if p[0] and p[1]]
    if not relevant:raise ValueError('no paired face ledgers: '+str(directory))
    scale=max(max(abs(a),abs(b)) for a,b in relevant)
    return max(abs(a+b) for a,b in relevant)/scale,len(relevant)

rows=[]
for label,directory in cases:
    log=(directory/'mpi-0.log').read_text()
    nr=[values(line) for line in log.splitlines() if line.startswith('[NR] status=')]
    nr=[x for x in nr if float(x['dt'])>0]
    fg=[values(line) for line in log.splitlines() if line.startswith('[LINEAR_FGMRES]')]
    hst=np.loadtxt(next(directory.glob('*.hst')),comments='#')
    mismatch,paired=face_mismatch(directory)
    row=dict(case=label,steps=len(nr),all_newton_converged=all(
            x['status']=='converged' for x in nr),
        max_nonlinear_final_l2=max(float(x['final_l2']) for x in nr),
        fgmres_solves=len(fg),total_fgmres_iterations=sum(int(x['iterations']) for x in fg),
        max_true_linear_relative_residual=max(float(x['relative_residual']) for x in fg),
        max_Er_relative_drift=float(np.max(abs(hst[:,11]-hst[0,11]))/abs(hst[0,11])),
        max_shared_face_mismatch_normalized=mismatch,paired_face_steps=paired,
        retry_count=log.count('[NR_TANGENTIAL_FULL_RETRY]'),
        direction_rejected_count=log.count('[NR_TANGENTIAL_DIRECTION_REJECTED]'))
    rows.append(row)
with output.open('w',newline='') as stream:
    w=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(rows)
for row in rows:print(row)
