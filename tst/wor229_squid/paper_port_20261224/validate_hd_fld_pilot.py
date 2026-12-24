#!/usr/bin/env python3
"""Validate the short HD+FLD output-bearing and 64-rank SQUID pilots."""
import csv
import glob
import json
import re
from pathlib import Path
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parent
PILOT=ROOT/'build_hd_fld_0:1952470.sqd'
FIELDS=('ranks','timed_steps','rank0_step_seconds','max_rank_rss_kb',
        'newton_max_residual_max','true_linear_residual_max',
        'min_rho','min_press','min_Er','mass_relative_change',
        'total_gas_plus_radiation_energy_relative_change')


def one(ranks):
    run=PILOT/'pilot_{}rank'.format(ranks)
    d=json.loads((run/'performance_rank0.json').read_text())
    solves=[float(v) for v in re.findall(
        r'\[LINEAR_FGMRES\] iterations=\d+ relative_residual=([\d.eE+-]+)',
        (run/'stdout.log').read_text())]
    assert len(solves)==len(d['steps'])+1
    rss=[]
    for p in run.glob('resources_*.txt'):
        rss.append(int(re.search(r'maxrss_kb=(\d+)',p.read_text()).group(1)))
    assert len(rss)==ranks
    result=dict.fromkeys(FIELDS,'')
    result.update(ranks=ranks,timed_steps=len(d['steps']),
                  rank0_step_seconds=d['wall_seconds']/len(d['steps']),
                  max_rank_rss_kb=max(rss),
                  newton_max_residual_max=max(s['newton_max'] for s in d['steps']),
                  true_linear_residual_max=max(solves))
    if ranks==1:
        files=sorted(run.glob('*.athdf'))
        assert files
        with h5py.File(files[-1]) as f:
            names=[x.decode() if isinstance(x,bytes) else x for x in f.attrs['VariableNames']]
            mins={name:float(np.min(f['prim'][i])) for i,name in enumerate(names)}
            result.update(min_rho=mins['rho'],min_press=mins['press'],min_Er=mins['Er'])
        hst=list(run.glob('*.hst'))
        assert len(hst)==1
        values=[[float(v) for v in line.split()] for line in hst[0].read_text().splitlines()
                if line and not line.startswith('#')]
        start,end=values[0],values[-1]
        result['mass_relative_change']=abs(end[2]-start[2])/start[2]
        initial=start[9]+start[12]
        final=end[9]+end[12]
        result['total_gas_plus_radiation_energy_relative_change']=abs(final-initial)/initial
    return result


def main():
    rows=[one(1),one(64)]
    with (ROOT/'hd_fld_pilot_validation.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    print('rows={}'.format(len(rows)))


if __name__=='__main__':main()
