#!/usr/bin/env python3
"""Recreate post-smoother, MG, and repeated timing diagnostic CSVs."""
import csv
import re
from pathlib import Path

here = Path(__file__).resolve().parent
results = here / 'results'
main = Path('/home/kosuke/simulation/wor216_direct_face_main_20261212')
repeat = Path('/home/kosuke/simulation/wor216_direct_timing_20261212')
post = Path('/home/kosuke/simulation/wor216_direct_post_sweep_20261212')
mg = Path('/home/kosuke/simulation/wor216_direct_mg_sweep_20261212')


def row(directory, problem, method, group, rep, post_smooth, mg_smooth):
    status = (directory / 'status.txt').read_text().strip()
    log = (directory / 'mpi-0.log').read_text()
    nr = [(s, int(n)) for s, n in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)', log)
          if s != 'dt_zero_initialization']
    fg = [(int(n), float(r)) for n, r in re.findall(
        r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)', log)]
    wall = float(re.search(r'wall_seconds=([0-9.]+)', (directory / 'time.txt').read_text())[1])
    cpu_values = re.findall(r'cpu time used\s*=\s*([0-9.eE+-]+)', log)
    cpu = float(cpu_values[-1]) if cpu_values else float('nan')
    return dict(group=group, problem=problem, method=method, replicate=rep,
                post_schur_smooth=post_smooth, mg_smooth_each_side=mg_smooth,
                status=status, steps=len(nr),
                converged=status == 'returncode=0' and len(nr) == 12
                and all(s == 'converged' for s, _ in nr),
                newton_iterations=sum(n for _, n in nr),
                fgmres_solves=len(fg), fgmres_iterations=sum(n for n, _ in fg),
                max_true_linear_relative_residual=max((r for _, r in fg), default=float('nan')),
                wall_seconds_with_startup=wall, athena_cpu_time_reported=cpu,
                retry_count=log.count('[NR_TANGENTIAL_FULL_RETRY]'))


rows = []
for problem in ('constant', 'varcoeff10'):
    for method in ('current', 'cellavg_pi', 'cubic', 'direct'):
        rows.append(row(main / problem / f'{method}_post0', problem, method,
                        'timing', 1, 0, 2))
        for rep in (2, 3):
            rows.append(row(repeat / problem / f'rep{rep}' / method, problem, method,
                            'timing', rep, 0, 2))
    for smooth in (1, 2, 4, 8):
        rows.append(row(post / problem / f'post{smooth}', problem, 'direct',
                        'post_sweep', 1, smooth, 2))
    for smooth in (0, 1):
        rows.append(row(mg / problem / f'mg{smooth}x{smooth}', problem, 'direct',
                        'mg_sweep', 1, 0, smooth))
    rows.append(row(main / problem / 'direct_post16', problem, 'direct',
                    'post_sweep', 1, 16, 2))
    rows.append(row(main / problem / 'direct_post0', problem, 'direct',
                    'post_sweep', 1, 0, 2))

with (results / 'direct_face_costs_20261212.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
for r in rows:
    print(r['group'], r['problem'], r['method'], r['replicate'],
          r['post_schur_smooth'], r['mg_smooth_each_side'],
          r['newton_iterations'], r['fgmres_iterations'],
          r['wall_seconds_with_startup'])
