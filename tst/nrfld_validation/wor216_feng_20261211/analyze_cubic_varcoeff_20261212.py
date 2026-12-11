#!/usr/bin/env python3
"""Analyze smooth-opacity cubic trial vs archived uniform numerical references."""
import csv
import importlib.util
import re
from pathlib import Path

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('base',here/'analyze_highR_reference.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
root=Path('/home/kosuke/simulation/wor216_feng_runs_20261211')
main=Path('/home/kosuke/simulation/wor216_cubic_varcoeff_20261212')
rows=[]
for contrast in (10,100):
    uniform=root/f'variable_coeff{contrast}_uniform'
    ref64=base.uniform_array(uniform/'n64',64,final_time=.003)
    ref128=base.uniform_array(uniform/'n128',128,final_time=.003)
    initial64=base.uniform_array(uniform/'n64',64,0,final_time=.003)
    initial128=base.uniform_array(uniform/'n128',128,0,final_time=.003)
    for mode in ('current','cubic'):
        directory=main/f'contrast{contrast}'/mode
        row=base.compare(directory,ref64,ref128,
                         f'contrast{contrast}_{mode}',final_time=.003)
        row['initial_Linf_vs_N128']=base.compare(
            directory,initial64,initial128,'initial',0,final_time=.003)['Linf_vs_N128']
        log=(directory/'mpi-0.log').read_text()
        nr=re.findall(r'\[NR\] status=(\w+) iterations=(\d+)',log)
        nr=[(s,i) for s,i in nr if s!='dt_zero_initialization']
        fg=re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)',log)
        row.update(newton_solves=len(nr),newton_total_iterations=sum(int(i) for s,i in nr),
            newton_all_converged=all(s=='converged' for s,i in nr),
            fgmres_solves=len(fg),fgmres_total_iterations=sum(int(i) for i,r in fg),
            max_true_linear_relative_residual=max(float(r) for i,r in fg))
        rows.append(row)
out=here/'results'/'athena_cubic_varcoeff_20261212.csv'
with out.open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
for row in rows:
    print(row['case'],row['L1_vs_N128'],row['L1_vs_Richardson'],
          row['interface_band_fraction_of_global_L1_vs_N128'],
          row['fgmres_total_iterations'])
