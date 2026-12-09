#!/usr/bin/env python3
"""Audit a common-time Gaussian sweep and separate temporal from spatial error."""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CHI = 2.99792458e10 / (3 * 1e-7 * 0.4) * 4000 / (4e10)**2
T0 = (4e10)**2 * 1e-7 * 0.4 / (4 * 2.99792458e10) / 4000 * 0.1
ER0 = 1e5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analytic_point(x, t):
    a = CHI*(t+T0)
    return ER0/(2*np.sqrt(np.pi*a))*np.exp(-(x-0.5)**2/(4*a))


def analytic_cell_average(x, dx, t):
    a = CHI*(t+T0)
    z = 2*np.sqrt(a)
    erf = np.fromiter((math.erf(float(v)) for v in (x+dx/2-0.5)/z), float)
    erf -= np.fromiter((math.erf(float(v)) for v in (x-dx/2-0.5)/z), float)
    return ER0*erf/(2*dx)


def read_profile(case, output_index=-1):
    files = sorted((case/'output').glob('*.athdf'))
    if not files:
        raise FileNotFoundError(case)
    path = files[output_index]
    with h5py.File(path) as h:
        names = [v.decode() if isinstance(v, bytes) else str(v)
                 for v in h.attrs['VariableNames']]
        idx = names.index('E_rad')
        x = np.asarray(h['x1v'], float).reshape(-1)
        er = np.asarray(h['user_out_var'][idx,:,0,0,:], float).reshape(-1)/1e7
        t = float(h.attrs['Time'])
        dtype = str(h['user_out_var'].dtype)
    p = np.argsort(x)
    return x[p], er[p], t, dtype, path


def elapsed_seconds(resource_text):
    match = re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([^\s]+)',
                      resource_text)
    if match is None:
        raise ValueError('missing launcher elapsed time')
    fields = [float(x) for x in match.group(1).split(':')]
    return sum(v*60**i for i,v in enumerate(reversed(fields)))


def pairs(text, prefix):
    return [dict(re.findall(r'(\w+)=([^\s]+)', line))
            for line in text.splitlines() if line.startswith(prefix)]


def rel_l1(a, b):
    return float(np.sum(np.abs(a-b))/np.sum(np.abs(b)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--partial', action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = list(csv.DictReader((a.run/'manifest.csv').open()))
    rows, profiles = [], {}
    for m in manifest:
        case = a.run/('case_'+m['case'])
        if not (case/'complete.txt').exists():
            if a.partial:
                continue
            raise RuntimeError(f'incomplete case: {case}')
        log = (case/'stdout.log').read_text()
        active = [r for r in pairs(log,'[NR] status=') if r.get('stage') == '0']
        linear = pairs(log,'[LINEAR_FGMRES]')
        target_steps = int(m['steps'])
        dt = float(m['dt'])
        t_final = float(m['final_time'])
        dts = np.array([float(r['dt']) for r in active])
        if len(active) != target_steps or not np.allclose(dts,dt,rtol=1e-12,atol=1e-14):
            raise RuntimeError(f'wrong timestep sequence: {case}')
        if abs(float(np.sum(dts))-t_final) > 1e-12*t_final:
            raise RuntimeError(f'wrong final time: {case}')
        if any(r.get('status') != 'converged' or float(r['final_l2']) > 1e-11
               or float(r['final_max']) > 1e-11 for r in active):
            raise RuntimeError(f'nonconverged Newton: {case}')
        if not linear or any(float(r['relative_residual']) > float(r['target'])
                             or r.get('breakdown') != '0' for r in linear):
            raise RuntimeError(f'nonconverged FGMRES: {case}')
        x, er, hdf_time, dtype, hdf_path = read_profile(case)
        xi, eri, initial_time, initial_dtype, initial_path = read_profile(case,0)
        if not np.array_equal(x,xi) or initial_time != 0 or initial_dtype != dtype:
            raise RuntimeError(f'initial output mismatch: {case}')
        if dtype != 'float64' or abs(hdf_time-t_final) > 2e-12*t_final:
            raise RuntimeError(f'HDF precision/time mismatch: {case}: {dtype} {hdf_time}')
        if not np.all(np.isfinite(er)) or np.min(er) <= 0:
            raise RuntimeError(f'nonpositive/nonfinite radiation: {case}')
        dx = 1/len(x)
        point = analytic_point(x,t_final)
        cell = analytic_cell_average(x,dx,t_final)
        point_initial = analytic_point(x,0.0)
        row = dict(case=m['case'],q=float(m['q_requested']),steps=target_steps,
                   dt=dt,time=t_final,hdf_sha256=sha(hdf_path),
                   input_sha256=sha(case/'input.used'),
                   er_min=float(np.min(er)),er_max=float(np.max(er)),
                   radiation_sum_relative_drift=float((np.sum(er)-np.sum(eri))/np.sum(eri)),
                   analytic_domain_sum_relative_drift=float((np.sum(point)-np.sum(point_initial))/np.sum(point_initial)),
                   final_domain_sum_relative_mismatch=float((np.sum(er)-np.sum(point))/np.sum(point)),
                   launcher_wall_s=elapsed_seconds((case/'resources.txt').read_text()),
                   analytic_point_l1=rel_l1(er,point),
                   analytic_cell_average_l1=rel_l1(er,cell),
                   max_nr_iterations=max(int(r['iterations']) for r in active),
                   max_nr_final_l2=max(float(r['final_l2']) for r in active),
                   max_nr_final_max=max(float(r['final_max']) for r in active),
                   fgmres_solves=len(linear),
                   fgmres_iterations=sum(int(r['iterations']) for r in linear),
                   max_true_linear_residual=max(float(r['relative_residual']) for r in linear))
        rows.append(row)
        if row['input_sha256'] != m['input_sha256']:
            raise RuntimeError(f'input SHA mismatch: {case}')
        profiles[float(m['q_requested'])] = (x,er)
    if not rows:
        raise RuntimeError('no completed cases')
    rows.sort(key=lambda r:r['q'])
    qref = rows[0]['q']
    xref, eref = profiles[qref]
    richardson = None
    if len(rows) >= 3 and np.isclose(rows[1]['q'],2*qref) \
            and np.isclose(rows[2]['q'],4*qref):
        q2, q4 = rows[1]['q'],rows[2]['q']
        richardson = 2*eref-profiles[q2][1]
        alternate = 2*profiles[q2][1]-profiles[q4][1]
        (a.out/'wor222_richardson_reference.json').write_text(json.dumps({
            'fine_q':qref,'coarse_q':q2,'check_q':q4,
            'extrapolation_formula':'2*u(fine_q)-u(coarse_q)',
            'two_extrapolation_relative_l1_difference':rel_l1(richardson,alternate),
            'minimum_extrapolated_Erad':float(np.min(richardson)),
            'qualification':'Extrapolated numerical time reference at fixed grid; pair agreement is not an independent proof of exact spatial accuracy.'
        },indent=2)+'\n')
    for row in rows:
        x, er = profiles[row['q']]
        if not np.array_equal(x,xref):
            raise RuntimeError('nonmatching grid')
        row['fine_reference_l1'] = rel_l1(er,eref)
        if richardson is not None:
            row['richardson_reference_l1'] = rel_l1(er,richardson)
        i = rows.index(row)
        row['successive_l1'] = rel_l1(er,profiles[rows[i-1]['q']][1]) if i else float('nan')
    cols = list(rows[0])
    with (a.out/'wor222_error_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,lineterminator="\n");w.writeheader();w.writerows(rows)
    with (a.out/'wor222_profiles.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(['x','analytic_point','analytic_cell_average']+
                                  (['richardson_time_reference'] if richardson is not None else [])+
                                  [f'q{r["q"]:g}' for r in rows])
        point=analytic_point(xref,rows[0]['time'])
        cell=analytic_cell_average(xref,1/len(xref),rows[0]['time'])
        for i,x in enumerate(xref):
            w.writerow([x,point[i],cell[i]]+
                       ([richardson[i]] if richardson is not None else [])+
                       [profiles[r['q']][1][i] for r in rows])
    plt.rcParams.update({'font.family':'serif','font.size':20,
                         'axes.labelsize':25,'xtick.labelsize':20,
                         'ytick.labelsize':20,'axes.linewidth':1.2,
                         'lines.linewidth':2,'lines.markersize':5})
    fig,ax=plt.subplots(1,2,figsize=(16,6),constrained_layout=True)
    q=np.array([r['q'] for r in rows])
    ax[0].loglog(q,[r['analytic_point_l1'] for r in rows],'-o',label='Point reference')
    ax[0].loglog(q,[r['analytic_cell_average_l1'] for r in rows],'-s',label='Cell average reference')
    ax[0].set(xlabel=r'$D_0\Delta t/\Delta x^2$',ylabel='Relative $L_1$ error')
    ax[0].legend(frameon=False,fontsize=15)
    ref_column = 'richardson_reference_l1' if richardson is not None else 'fine_reference_l1'
    ref_label = 'Against extrapolated $q\\to0$' if richardson is not None else f'Against q={qref:g}'
    ax[1].loglog(q,[r[ref_column] for r in rows],'-o',label=ref_label)
    if len(rows)>2:
        ax[1].loglog(q[1:],[r['successive_l1'] for r in rows[1:]],'-s',label='Successive steps')
    ax[1].set(xlabel=r'$D_0\Delta t/\Delta x^2$',ylabel='Relative $L_1$ difference')
    ax[1].legend(frameon=False,fontsize=15)
    fig.savefig(a.out/'wor222_temporal_error.pdf')
    fig.savefig(a.out/'wor222_temporal_error.png',dpi=180)
    print(f'cases={len(rows)} reference_q={qref:g} out={a.out}')
    for r in rows:
        print(r['case'],f"analytic_point={r['analytic_point_l1']:.6g}",
              f"analytic_cell={r['analytic_cell_average_l1']:.6g}",
              f"fine_ref={r['fine_reference_l1']:.6g}")


if __name__=='__main__':
    main()
