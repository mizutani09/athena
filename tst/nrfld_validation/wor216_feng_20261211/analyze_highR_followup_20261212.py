#!/usr/bin/env python3
"""Analyze Slurm 362853 with the archived N128 numerical reference."""
from __future__ import annotations
import csv
import importlib.util
import re
from pathlib import Path

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('base',here/'analyze_highR_reference.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
uniform=Path('/home/kosuke/simulation/wor216_feng_runs_20261211/variable_limiter_highR_uniform')
follow=Path('/home/kosuke/simulation/wor216_highR_followup_20261212')
ref64=base.uniform_array(uniform/'n64',64)
ref128=base.uniform_array(uniform/'n128',128)
initial64=base.uniform_array(uniform/'n64',64,0)
initial128=base.uniform_array(uniform/'n128',128,0)
rows=[]
for name in ('current','normal_only','cellavg_pi','fine_bilinear'):
    directory=follow/name
    row=base.compare(directory,ref64,ref128,name)
    row['initial_Linf_vs_N128']=base.compare(directory,initial64,initial128,name,0)['Linf_vs_N128']
    log=(directory/'mpi-0.log').read_text()
    nr=re.findall(r'\[NR\] status=(\w+) iterations=(\d+)',log)
    nr=[(s,i) for s,i in nr if s!='dt_zero_initialization']
    fg=re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)',log)
    row['newton_solves']=len(nr)
    row['newton_total_iterations']=sum(int(i) for s,i in nr)
    row['newton_all_converged']=all(s=='converged' for s,i in nr)
    row['fgmres_solves']=len(fg)
    row['fgmres_total_iterations']=sum(int(i) for i,r in fg)
    row['max_true_linear_relative_residual']=max(float(r) for i,r in fg)
    rows.append(row)
out=here/'results'/'athena_highR_followup_20261212.csv'
with out.open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
for row in rows:
    print(row['case'],row['L1_vs_N128'],
          row['interface_band_fraction_of_global_L1_vs_N128'],
          row['fgmres_total_iterations'],row['newton_total_iterations'])
