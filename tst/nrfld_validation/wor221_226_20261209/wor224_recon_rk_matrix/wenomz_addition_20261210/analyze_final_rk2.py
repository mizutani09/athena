#!/usr/bin/env python3
"""Compare PLM, 3f, WENO-Z, WENO-MZ at three advection speeds (RK2)."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MATRIX = HERE.parent
sys.path.insert(0, str(MATRIX))
from analyze_matrix import BACKGROUNDS, FIELDS, TIME_UNIT, align_moving, load_case, read

ROOT = Path('/home/kosuke/simulation')
OUT = HERE / 'results_final_rk2'
SPEEDS = {'v1': 1e6, 'v4': 4e6, 'v8': 8e6}
ORDERS = ('2', '3f', 'wenoz', 'wenomz')
COLORS = {'2': '#333333', '3f': '#d95f02', 'wenoz': '#1b9e77', 'wenomz': '#7570b3'}
LABELS = {'2': 'PLM', '3f': 'PPM (3f)', 'wenoz': 'WENO-Z', 'wenomz': 'WENO-MZ'}
BASE = ROOT / 'wor224_recon_rk_matrix_runs_20261209/full_overlay_job360355'
PLM = ROOT / 'wor221_226_runs_20261209/wor224_pulse_full128_job359835'
MZ1 = ROOT / 'wor224_wenomz_runs_20261210/full_rk2_job361396'
MZ_SPEED = ROOT / 'wor224_wenomz_runs_20261210/speed_rk2_job361423'
PLM_SPEED = ROOT / 'wor224_wenomz_runs_20261210/speed_plm_rk2_job361431'
SPEED_OLD = ROOT / 'wor224_speed_sweep_runs_20261209/full_runs'
OTHER = {
    ('v4', '3f'): SPEED_OLD / 'full_v4_ppm_job360743',
    ('v4', 'wenoz'): SPEED_OLD / 'full_v4_other_job360744',
    ('v8', '3f'): SPEED_OLD / 'full_v8_3f_rk2_debug_job360832',
    ('v8', 'wenoz'): SPEED_OLD / 'full_v8_wenoz_rk2_debug_job360836',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case(order, tag, frame):
    if tag == 'v1':
        if order == '2':
            return PLM, f'{frame}_plm'
        if order == 'wenomz':
            return MZ1, f'{frame}_wenomz_rk2'
        return BASE, f'{frame}_{order}_rk2'
    if frame == 'static':
        return case(order, 'v1', frame)
    root = (MZ_SPEED if order == 'wenomz' else
            PLM_SPEED if order == '2' else OTHER[tag, order])
    return root, f'{tag}_moving_{"plm" if order == "2" else order}_rk2'


def canonical_input(path):
    s = path.read_text()
    return re.sub(r'(?m)^(problem_id|v0)\s*=\s*[^\n]+$',
                  lambda m: m.group(1) + ' = <variable>', s)


def all_methods_input(path):
    s=canonical_input(path)
    return re.sub(r'(?m)^xorder\s*=\s*[^\n]+$',
                  'xorder = <variable>',s)


def wall(path):
    m = re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(\S+)',
                  path.read_text())
    if not m:
        raise ValueError(f'wall time missing: {path}')
    return sum(float(v)*60**i for i, v in enumerate(reversed(m.group(1).split(':'))))


def plot_metrics(rows):
    by = {(r['speed_tag'], r['xorder']): r for r in rows}
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    labels = ((('rho_l1', r'$\rho$ contrast $L_1$'),
               ('Tgas_l1', r'$T_{\rm gas}$ contrast $L_1$')),
              (('Erad_l1', r'$E_{\rm rad}$ contrast $L_1$'),
               ('delta_v_over_vadv_max', r'Max $|\Delta v_x|/v_{\rm adv}$')))
    for row in range(2):
        for col in range(2):
            key, ylabel = labels[row][col]
            a = ax[row, col]
            for order in ORDERS:
                a.plot((6, 24, 48), [by[tag, order][key] for tag in SPEEDS],
                       '-o', color=COLORS[order], label=LABELS[order])
            a.set(xlabel='Imposed travel [cells]', ylabel=ylabel, xticks=(6, 24, 48))
            a.grid(alpha=.2)
    ax[0, 0].legend(frameon=False, fontsize=13)
    fig.savefig(OUT/'wor224_pulse_four_methods_speed_metrics.pdf', metadata={'CreationDate': None})
    fig.savefig(OUT/'wor224_pulse_four_methods_speed_metrics.png',dpi=120)
    plt.close(fig)


def plot_profiles(tag, profiles):
    fig, ax = plt.subplots(3, 2, figsize=(14, 13), layout='constrained', sharex=True)
    names={'rho':r'$\rho$ [g cm$^{-3}$]',
           'Tgas':r'$T_{\rm gas}$ [K]',
           'Erad':r'$E_{\rm rad}$ [erg cm$^{-3}$]'}
    for i, field in enumerate(('rho', 'Tgas', 'Erad')):
        for order in ORDERS:
            p = profiles[tag, order]
            x = p['x']
            ax[i, 0].plot(x, p[f'{field}_static'], '-', color=COLORS[order],
                          label=LABELS[order])
            ax[i, 0].plot(x, p[f'{field}_moving_aligned'], '--', color=COLORS[order])
            amp = np.max(abs(p[f'{field}_static']-BACKGROUNDS[field]))
            ax[i, 1].plot(x, p[f'{field}_difference']/amp, color=COLORS[order],
                          label=LABELS[order])
        ax[i, 0].set_ylabel(names[field])
        ax[i, 1].set_ylabel(names[field].split(' [')[0] + ' difference / pulse amplitude')
        ax[i, 1].axhline(0, color='0.5', lw=1)
    for a in ax.flat:
        a.set_xlim(-512,512)
        a.grid(alpha=.15)
    ax[0, 0].legend(frameon=False, fontsize=12, ncol=2,
                    title='Solid: static; dashed: aligned moving')
    for a in ax[-1]:
        a.set_xlabel('$x$ [cm], moving frame aligned by $v_{\\rm adv}t$')
    fig.savefig(OUT/f'wor224_pulse_four_methods_{tag}_profiles.pdf',
                metadata={'CreationDate': None})
    fig.savefig(OUT/f'wor224_pulse_four_methods_{tag}_profiles.png',dpi=120)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':16, 'axes.labelsize':19,
                         'xtick.labelsize':16, 'ytick.labelsize':16,
                         'axes.linewidth':1.2, 'lines.linewidth':2,
                         'lines.markersize':7, 'pdf.fonttype':42})
    rows=[]; profiles={}; manifest={}; common_input=None
    for tag, speed in SPEEDS.items():
        for order in ORDERS:
            sr, sl = case(order, tag, 'static')
            mr, ml = case(order, tag, 'moving')
            current=all_methods_input(mr/ml/'input.used')
            if common_input is None:common_input=current
            if current!=common_input:
                raise ValueError(f'cross-method physical input mismatch: {tag}/{order}')
            static=load_case(sr, sl); moving=load_case(mr, ml)
            if canonical_input(sr/sl/'input.used') != canonical_input(mr/ml/'input.used'):
                raise ValueError(f'nonmatched inputs: {tag}/{order}')
            if not np.array_equal(static['x'], moving['x']):
                raise ValueError(f'grid mismatch: {tag}/{order}')
            sf=sorted((sr/sl/'output').glob('*.uov_x_final.*.athdf'))[0]
            mf=sorted((mr/ml/'output').glob('*.uov_x_final.*.athdf'))[0]
            _,u0,_,_=read(sf); _,v0,_,_=read(mf)
            for field in ('rho','Tgas','Erad'):
                # Boosted total-energy subtraction can move Tgas by one ULP.
                if not np.allclose(u0[field],v0[field],rtol=1e-14,atol=0):
                    raise ValueError(f'initial mismatch: {tag}/{order}/{field}')
            if np.max(abs((v0['vel1']-speed)-u0['vel1'])) > 1e-7:
                raise ValueError(f'initial velocity mismatch: {tag}/{order}')
            x=static['x']; shift=speed*static['time']*TIME_UNIT
            aligned={f:align_moving(x,moving['profile'][f],shift) for f in FIELDS}
            aligned['vel1'] -= speed
            p={'x':x,'shift_cm':shift}
            for f in FIELDS:
                p[f'{f}_static']=static['profile'][f]
                p[f'{f}_moving_aligned']=aligned[f]
                p[f'{f}_difference']=aligned[f]-static['profile'][f]
            profiles[tag,order]=p
            with (OUT/f'profile_{tag}_{order}.csv').open('w',newline='') as h:
                w=csv.writer(h,lineterminator='\n');w.writerow(p)
                for i in range(len(x)):
                    w.writerow([v[i] if isinstance(v,np.ndarray) else v for v in p.values()])
            row={'speed_tag':tag,'v_adv_cm_s':speed,'travel_cells':shift/8,
                 'xorder':order,'integrator':'rk2','static_cycles':static['cycles'],
                 'moving_cycles':moving['cycles'],
                 'delta_v_over_vadv_max':float(np.max(abs(p['vel1_difference']))/speed),
                 'static_wall_s':wall(sr/sl/'resources.txt'),
                 'moving_wall_s':wall(mr/ml/'resources.txt'),
                 'moving_mass_drift':moving['mass_drift'],
                 'moving_energy_drift':moving['energy_drift'],
                 'static_mass_drift':static['mass_drift'],
                 'static_energy_drift':static['energy_drift'],
                 'saved_fields_positive':True,
                 'moving_transverse_rho_spread':moving['spread']['rho'],
                 'moving_transverse_Tgas_spread':moving['spread']['Tgas'],
                 'moving_newton_max':moving['status']['max_newton_iterations'],
                 'moving_fgmres_iterations':moving['status']['fgmres_iterations'],
                 'moving_backward_retries':moving['status']['backward_retry_count'],
                 'static_backward_retries':static['status']['backward_retry_count'],
                 'static_true_linear_residual_max':static['status']['max_true_linear_residual'],
                 'static_nonlinear_residual_max':static['status']['max_newton_final_max'],
                 'moving_true_linear_residual_max':moving['status']['max_true_linear_residual'],
                 'moving_nonlinear_residual_max':moving['status']['max_newton_final_max']}
            for f in BACKGROUNDS:
                row[f'{f}_l1']=float(np.sum(abs(p[f'{f}_difference']))/
                                   np.sum(abs(p[f'{f}_static']-BACKGROUNDS[f])))
            rows.append(row)
            manifest[f'{tag}_{order}']={'static':str(sr/sl),'moving':str(mr/ml),
                'static_input_sha':sha(sr/sl/'input.used'),
                'moving_input_sha':sha(mr/ml/'input.used'),
                'static_final_sha':static['final_hdf_sha256'],
                'moving_final_sha':moving['final_hdf_sha256'],
                'static_binary_sha':(sr/'binary.sha256').read_text().split()[0],
                'moving_binary_sha':(mr/'binary.sha256').read_text().split()[0]}
    with (OUT/'wor224_pulse_four_methods_rk2_metrics.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    plot_metrics(rows)
    for tag in SPEEDS:
        plot_profiles(tag,profiles)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for row in rows:
        print(row['speed_tag'],row['xorder'],row['Tgas_l1'],row['Erad_l1'])


if __name__=='__main__':main()
