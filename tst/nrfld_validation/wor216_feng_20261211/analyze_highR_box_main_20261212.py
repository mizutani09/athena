#!/usr/bin/env python3
"""Compare 12-step box-patch FLD runs with existing uniform references."""
import csv
import importlib.util
import re
from pathlib import Path

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('base', here / 'analyze_highR_reference.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
uniform = Path('/home/kosuke/simulation/wor216_feng_runs_20261211/variable_limiter_highR_uniform')
root = Path('/home/kosuke/simulation/wor216_highR_box_main_20261212')
ref64 = base.uniform_array(uniform / 'n64', 64)
ref128 = base.uniform_array(uniform / 'n128', 128)
initial64 = base.uniform_array(uniform / 'n64', 64, 0)
initial128 = base.uniform_array(uniform / 'n128', 128, 0)
rows = []
for mode in ('current', 'cubic'):
    directory = root / mode
    row = base.compare(directory, ref64, ref128, mode)
    row['initial_Linf_vs_N128'] = base.compare(directory, initial64, initial128, mode, 0)['Linf_vs_N128']
    log = (directory / 'mpi-0.log').read_text()
    nr = [x for x in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)', log)
          if x[0] != 'dt_zero_initialization']
    fg = re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)', log)
    row.update(steps=len(nr), all_newton_converged=all(x[0] == 'converged' for x in nr),
               newton_total_iterations=sum(int(x[1]) for x in nr),
               fgmres_total_iterations=sum(int(x[0]) for x in fg),
               max_true_linear_relative_residual=max(float(x[1]) for x in fg),
               retry_count=log.count('[NR_TANGENTIAL_FULL_RETRY]'))
    rows.append(row)
out = here / 'results' / 'athena_highR_box_main_20261212.csv'
with out.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
for row in rows:
    print(row['case'], row['L1_vs_N128'], row['L1_vs_Richardson'], row['steps'])
