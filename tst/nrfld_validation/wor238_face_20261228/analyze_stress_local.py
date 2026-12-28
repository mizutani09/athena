#!/usr/bin/env python3
"""Summarize WOR-238 difficult local B/D runs using double HDF5 outputs."""
import csv
import glob
import re
from pathlib import Path

import numpy as np

from analyze_evolved import solver_info
from analyze_oblique import read_full, measure
from analyze_xd_convergence import restrict

BASE=Path(__file__).resolve().parent
CASES=('sharp','thick_face','thick_inner','thin_face_01','thin_face')
FIELDS=('rho','vel1','vel2','vel3','Pgas','Erad','lambda')


def write(path, rows):
    if not rows:return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def load(run):
    files=sorted(glob.glob(str(run/'*.uov_x_final.*.athdf')))
    if len(files)<2:return None
    return read_full(files[0]),read_full(files[-1])


def main():
    metrics=[]; comparisons=[];states={}
    for label,dirname in (('b16','stress_long'),('b8','stress_long_b8'),
                          ('n64','stress_highres')):
        for case in CASES:
            for method in ('B','D'):
                run=BASE/dirname/f'{case}_{method}'
                if not run.exists():continue
                log=(run/'run.log').read_text(errors='replace')
                pair=load(run)
                if pair is None:
                    fatal=re.search(r'FATAL ERROR in ([^\n]+)\n([^\n]+)',log)
                    metrics.append(dict(layout=label,case=case,method=method,
                        status='failed',reason=' '.join(fatal.groups()) if fatal else '',
                        time='',cycles='',rho_min='',Erad_min='',lambda_min='',lambda_max='',
                        vmax='',max_mach='',Ptot_range='',mass_rel='',energy_rel='',
                        newton_fail='',newton_iter='',linear_iter='',linear_residual_max=''))
                    continue
                (t0,v0,d0),(t,v,d)=pair
                states[label,case,method]=pair[-1][-1]
                m0=measure(t0,v0,d0);m=measure(t,v,d)
                speed=np.sqrt(d['vel1']**2+d['vel2']**2+d['vel3']**2)
                cs=np.sqrt((5.0/3.0)*d['Pgas']/d['rho'])
                ptotal=d['Pgas']+d['Erad']/3
                info=solver_info(run/'run.log')
                cycles=re.findall(r'^time=[^\n]+ cycle=(\d+)',log,re.M)
                metrics.append(dict(layout=label,case=case,method=method,
                    status='completed',reason='',time=t,cycles=cycles[-1] if cycles else '',
                    rho_min=m['rho_min'],Erad_min=m['Erad_min'],
                    lambda_min=m['lambda_min'],lambda_max=m['lambda_max'],
                    vmax=m['vmax'],max_mach=float(np.max(speed/cs)),
                    Ptot_range=float(np.ptp(ptotal)),
                    mass_rel=(m['mass']-m0['mass'])/m0['mass'],
                    energy_rel=(m['energy']-m0['energy'])/m0['energy'],
                    newton_fail=info['newton_fail'],newton_iter=info['newton_iter'],
                    linear_iter=info['linear_iter'],
                    linear_residual_max=info['linear_residual_max']))
    for case in CASES:
        for left,right in ((('b16',case,'B'),('b16',case,'D')),
                           (('b16',case,'B'),('b8',case,'B')),
                           (('b16',case,'D'),('b8',case,'D'))):
            if left not in states or right not in states:continue
            a=states[left];b=states[right]
            for q in FIELDS:
                delta=np.abs(a[q]-b[q])
                comparisons.append(dict(case=case,left='_'.join(left),right='_'.join(right),
                    quantity=q,L1=float(delta.mean()),Linf=float(delta.max())))
    for case in CASES:
        for method in ('B','D'):
            left=('b16',case,method);right=('n64',case,method)
            if left not in states or right not in states:continue
            for q in FIELDS:
                delta=np.abs(states[left][q]-restrict(states[right][q],2))
                comparisons.append(dict(case=case,left='_'.join(left),
                    right='_'.join(right)+'_restricted',quantity=q,
                    L1=float(delta.mean()),Linf=float(delta.max())))
    write(BASE/'stress_metrics.csv',metrics)
    write(BASE/'stress_comparison.csv',comparisons)
    for row in metrics:
        print(row['layout'],row['case'],row['method'],row['status'],
              'cycles',row['cycles'],'rho_min',row['rho_min'],
              'Erad_min',row['Erad_min'],'mass_rel',row['mass_rel'],
              'energy_rel',row['energy_rel'])
    for row in comparisons:
        if row['quantity']=='rho':print('compare',row)


if __name__=='__main__':main()
