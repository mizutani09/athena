#!/usr/bin/env python3
"""Double-precision local pulse metrics for the WOR-239 A/B/C pilot."""
import csv
import glob
import re
from pathlib import Path

import h5py
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE / 'pulse_runs'
GAMMA = 5.0 / 3.0


def load(mode, index):
    path = glob.glob(str(ROOT / mode / f'*.uov_x_final.{index:05d}.athdf'))[0]
    with h5py.File(path) as f:
        names = [x.decode() for x in f.attrs['VariableNames']]
        order = np.argsort(f['x1v'][:, 0])
        data = {name: f['user_out_var'][j, order, 0, 0, :].reshape(-1)
                for j, name in enumerate(names)}
        return float(f.attrs['Time']), data


def integrals(data):
    rho = data['rho']
    speed2 = data['vel1']**2 + data['vel2']**2 + data['vel3']**2
    return float(np.sum(rho)), float(np.sum(
        data['Pgas'] / (GAMMA - 1) + 0.5 * rho * speed2 + data['Erad']))


rows = []
final = {}
for mode in 'ABC':
    t0, initial = load(mode, 0)
    t, data = load(mode, 1)
    final[mode] = data
    m0, e0 = integrals(initial)
    mass, energy = integrals(data)
    log = (ROOT / mode / 'run.log').read_bytes().replace(b'\0', b'').decode(errors='replace')
    count_lines = re.findall(r'\[WOR239_STAR_COUNTS\] ([^\n]+)', log)
    def total(key):
        return sum(int(re.search(r'\b' + key + r'=(\d+)', line).group(1))
                   for line in count_lines)
    rows.append(dict(mode=mode, time=t, rho_min=float(data['rho'].min()),
                     Erad_min=float(data['Erad'].min()),
                     vmax=float(data['vel_mag'].max()),
                     mass_rel=(mass - m0) / m0,
                     total_energy_rel=(energy - e0) / e0,
                     star_attempts=total('attempts'),
                     invalid_ratio=total('invalid_ratio'),
                     nonpositive=total('nonpositive'),
                     nonfinite=total('nonfinite')))
with (BASE / 'pulse_metrics.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)

pairs = []
for mode in 'BC':
    for field in ('rho', 'vel1', 'Pgas', 'Erad'):
        delta = np.abs(final[mode][field] - final['A'][field])
        pairs.append(dict(method=mode, reference='A', field=field,
                          L1=float(delta.mean()), Linf=float(delta.max())))
with (BASE / 'pulse_pairwise.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=pairs[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(pairs)
for row in rows:
    print(row)
