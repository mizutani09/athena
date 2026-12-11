#!/usr/bin/env python3
"""Numerical health of the one-step box-patch corner/edge pilot."""
import csv
import re
from pathlib import Path

import h5py
import numpy as np

here = Path(__file__).resolve().parent
root = Path('/home/kosuke/simulation/wor216_highR_box_20261212')
rows = []
for mode in ('current', 'cubic'):
    directory = root / mode
    log = (directory / 'mpi-0.log').read_text()
    nr = [x for x in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)', log)
          if x[0] != 'dt_zero_initialization']
    fg = re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)', log)
    files = sorted(directory.glob('*.fields.*.athdf'))
    if len(files) != 2:
        raise ValueError((mode, len(files)))
    with h5py.File(files[-1]) as h:
        names = [x.decode() if isinstance(x, bytes) else x for x in h.attrs['VariableNames']]
        Er = np.asarray(h['user_out_var'][names.index('Er')])
        final_time = float(h.attrs['Time'])
        block_count = len(h['Levels'])
    history = np.loadtxt(next(directory.glob('*.hst')), comments='#')
    rows.append(dict(case=mode, steps=len(nr), final_time=final_time,
                     meshblocks=block_count, all_converged=all(x[0] == 'converged' for x in nr),
                     newton_iterations=sum(int(x[1]) for x in nr),
                     fgmres_iterations=sum(int(x[0]) for x in fg),
                     max_true_linear_relative_residual=max(float(x[1]) for x in fg),
                     min_Er=float(Er.min()), max_Er=float(Er.max()),
                     max_Er_relative_drift=float(np.max(abs(history[:, 11] - history[0, 11])) / abs(history[0, 11])),
                     retry_count=log.count('[NR_TANGENTIAL_FULL_RETRY]')))
out = here / 'results' / 'athena_highR_box_pilot_20261212.csv'
with out.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
for row in rows:
    print(row)
