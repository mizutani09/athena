#!/usr/bin/env python3
"""Box refinement accuracy and solver-recorded common-flux pairing."""
import csv
import importlib.util
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('reference', here / 'analyze_highR_reference.py')
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
directory = Path('/home/kosuke/simulation/wor216_direct_box_20261212')
uniform = Path('/home/kosuke/simulation/wor216_feng_runs_20261211/variable_limiter_highR_uniform')
r64 = ref.uniform_array(uniform / 'n64', 64)
r128 = ref.uniform_array(uniform / 'n128', 128)
row = ref.compare(directory, r64, r128, 'direct_box')
log = (directory / 'mpi-0.log').read_text()
nr = [(s, int(n)) for s,n in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)', log)
      if s != 'dt_zero_initialization']
fg = [(int(n),float(r)) for n,r in re.findall(
    r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)', log)]
history = np.loadtxt(next(directory.glob('*.hst')), comments='#')
row.update(steps=len(nr), converged=all(s == 'converged' for s,_ in nr),
           newton_iterations=sum(n for _,n in nr),
           fgmres_iterations=sum(n for n,_ in fg),
           max_true_linear_relative_residual=max(r for _,r in fg),
           max_Er_relative_drift=float(np.max(abs(history[:,11]-history[0,11]))/abs(history[0,11])),
           retry_count=log.count('[NR_TANGENTIAL_FULL_RETRY]'))

cycles = defaultdict(list)
for path in directory.glob('face_rank_*.log'):
    for line in path.read_text().splitlines():
        if not line.startswith('[NR_INTERFACE_LEDGER]'):
            continue
        values = dict(piece.split('=',1) for piece in line.split()[1:] if '=' in piece)
        item = {k: int(v) if k in ('cycle','stage','gid','level','rank') else float(v)
                for k,v in values.items()}
        cycles[(item['cycle'],item['stage'])].append(item)

pairs = []
for (cycle,stage),blocks in sorted(cycles.items()):
    for coarse in blocks:
        for axis in (1,2,3):
            for side in (0,1):
                face = coarse[f'x{axis}'+('min' if side == 0 else 'max')]
                fine = [b for b in blocks if b['level'] == coarse['level']+1
                        and abs(b[f'x{axis}'+('max' if side == 0 else 'min')]-face)<1e-12
                        and all(b[f'x{a}min'] >= coarse[f'x{a}min']-1e-12
                                and b[f'x{a}max'] <= coarse[f'x{a}max']+1e-12
                                for a in (1,2,3) if a != axis)]
                if not fine:
                    continue
                if len(fine) != 4:
                    raise ValueError((cycle,coarse['gid'],axis,side,len(fine)))
                ch = 'xyz'[axis-1]
                direction = 'minus' if side == 0 else 'plus'
                opposite = 'plus' if side == 0 else 'minus'
                cf = coarse[f'{ch}{direction}_delta']
                ff = sum(b[f'{ch}{opposite}_delta'] for b in fine)
                scale = max(abs(cf),abs(ff),1e-30)
                pairs.append(dict(cycle=cycle,stage=stage,coarse_gid=coarse['gid'],
                                  axis=axis,side=direction,
                                  coarse_integrated_delta=cf,
                                  fine_sum_integrated_delta=ff,
                                  abs_mismatch=abs(cf+ff),
                                  relative_mismatch=abs(cf+ff)/scale))
if not pairs:
    raise ValueError('no paired coarse/fine faces')
row.update(common_face_pairs=len(pairs),
           max_common_face_relative_mismatch=max(p['relative_mismatch'] for p in pairs),
           max_common_face_absolute_mismatch=max(p['abs_mismatch'] for p in pairs))
for name, data in [('direct_face_box_20261212.csv',[row]),
                   ('direct_face_box_flux_pairs_20261212.csv',pairs)]:
    with (here / 'results' / name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,data[0].keys(),lineterminator='\n')
        writer.writeheader(); writer.writerows(data)
print(row['L1_vs_N128'],row['newton_iterations'],row['fgmres_iterations'],
      row['common_face_pairs'],row['max_common_face_relative_mismatch'])
