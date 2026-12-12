#!/usr/bin/env python3
"""Matched 12-step ablation of post-Schur smoothing on high-R SMR runs."""
import csv
import importlib.util
import re
from pathlib import Path

import h5py
import numpy as np

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('reference', here / 'analyze_highR_reference.py')
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
new = Path('/home/kosuke/simulation/wor216_highR_no_post_full_20261212')
old = {
    'constant': Path('/home/kosuke/simulation/wor216_highR_cubic_20261212/main'),
    'varcoeff10': Path('/home/kosuke/simulation/wor216_highR_varcoeff10_20261212/main'),
}
uniform = {
    'constant': Path('/home/kosuke/simulation/wor216_feng_runs_20261211/variable_limiter_highR_uniform'),
    'varcoeff10': Path('/home/kosuke/simulation/wor216_highR_varcoeff10_20261212/uniform'),
}


def stats(directory, ref64, ref128, label):
    row = ref.compare(directory, ref64, ref128, label)
    log = (directory / 'mpi-0.log').read_text()
    nr = [(s, int(n)) for s, n in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)', log)
          if s != 'dt_zero_initialization']
    fg = [(int(n), float(r)) for n, r in re.findall(
        r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)', log)]
    row.update(steps=len(nr), converged=all(s == 'converged' for s, _ in nr),
               newton_iterations=sum(n for _, n in nr), linear_solves=len(fg),
               fgmres_iterations=sum(n for n, _ in fg),
               fgmres_per_solve=sum(n for n, _ in fg) / len(fg),
               max_true_linear_relative_residual=max(r for _, r in fg),
               retries=log.count('[NR_TANGENTIAL_FULL_RETRY]'))
    return row


rows = []
for problem in ('constant', 'varcoeff10'):
    r64 = ref.uniform_array(uniform[problem] / 'n64', 64)
    r128 = ref.uniform_array(uniform[problem] / 'n128', 128)
    for method in ('current', 'cellavg_pi', 'cubic'):
        for sweep, root in ((16, old[problem]), (0, new / problem)):
            directory = root / method
            if (directory / 'status.txt').read_text().strip() != 'returncode=0':
                raise ValueError(directory)
            row = stats(directory, r64, r128, method)
            row.update(problem=problem, post_schur_smooth=sweep, method=method)
            rows.append(row)

out = here / 'results' / 'highR_no_post_smooth_full_20261212.csv'
with out.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(row['problem'], row['method'], row['post_schur_smooth'],
          row['L1_vs_N128'], row['newton_iterations'], row['fgmres_iterations'],
          row['fgmres_per_solve'], row['converged'])
