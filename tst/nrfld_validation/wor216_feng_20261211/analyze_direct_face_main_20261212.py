#!/usr/bin/env python3
"""Analyze matched direct-face trial against saved uniform numerical controls."""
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
root = Path('/home/kosuke/simulation/wor216_direct_face_main_20261212')
uniform = {
    'constant': Path('/home/kosuke/simulation/wor216_feng_runs_20261211/variable_limiter_highR_uniform'),
    'varcoeff10': Path('/home/kosuke/simulation/wor216_highR_varcoeff10_20261212/uniform'),
}
rows = []
for problem in ('constant', 'varcoeff10'):
    r64 = ref.uniform_array(uniform[problem] / 'n64', 64)
    r128 = ref.uniform_array(uniform[problem] / 'n128', 128)
    for label in ('current_post0', 'cellavg_pi_post0', 'cubic_post0',
                  'direct_post0', 'direct_post16'):
        d = root / problem / label
        if (d / 'status.txt').read_text().strip() != 'returncode=0':
            raise RuntimeError(d)
        row = ref.compare(d, r64, r128, label)
        log = (d / 'mpi-0.log').read_text()
        nr = [(s, int(n)) for s, n in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)', log)
              if s != 'dt_zero_initialization']
        fg = [(int(n), float(r)) for n, r in re.findall(
            r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)', log)]
        times = dict(re.findall(r'(wall_seconds|max_rss_kb)=([0-9.]+)', (d / 'time.txt').read_text()))
        cpu = re.findall(r'cpu time used\s*=\s*([0-9.eE+-]+)', log)
        history = np.loadtxt(next(d.glob('*.hst')), comments='#')
        row.update(problem=problem, method=label.split('_post')[0],
                   post_schur_smooth=int(label.split('post')[1]), steps=len(nr),
                   converged=all(s == 'converged' for s, _ in nr),
                   newton_iterations=sum(n for _, n in nr),
                   fgmres_solves=len(fg), fgmres_iterations=sum(n for n, _ in fg),
                   fgmres_per_solve=sum(n for n, _ in fg) / len(fg),
                   max_true_linear_relative_residual=max(r for _, r in fg),
                   retry_count=log.count('[NR_TANGENTIAL_FULL_RETRY]'),
                   max_Er_relative_drift=float(np.max(abs(history[:, 11]-history[0, 11]))/abs(history[0, 11])),
                   wall_seconds_including_MPI_startup=float(times['wall_seconds']),
                   athena_cpu_time_reported=float(cpu[-1]))
        rows.append(row)
out = here / 'results' / 'direct_face_main_20261212.csv'
with out.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
for row in rows:
    print(row['problem'], row['case'], row['L1_vs_N128'],
          row['newton_iterations'], row['fgmres_iterations'],
          row['wall_seconds_including_MPI_startup'], row['converged'])
