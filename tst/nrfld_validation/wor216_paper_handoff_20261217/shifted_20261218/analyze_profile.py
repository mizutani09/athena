#!/usr/bin/env python3
"""Summarize per-rank performance timers for the shifted-pulse trials."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import h5py
import numpy as np


def snapshot_stats(path: Path) -> tuple[float,float,float]:
    with h5py.File(path) as h:
        total=0.0
        minimum=float('inf')
        for block in range(len(h['Levels'])):
            er=np.asarray(h['user_out_var'][0,block])
            dx=float(h['x1f'][block,1]-h['x1f'][block,0])
            total+=float(er.sum())*dx**3
            minimum=min(minimum,float(er.min()))
        return total,minimum,float(h.attrs['Time'])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--folder', default='profile_runs',
                        help='Directory under root; profile_runs, mg_runs, mg_tune_runs, or placement_profile_runs.')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for run in sorted((args.root / args.folder).glob('*')):
        if not run.is_dir():
            continue
        match = re.fullmatch(
            r'(center|diagonal)_(s32|s64)_(tangent_on|tangent_off|guarded|control|moved)'
            r'(?:_(mg2|smooth11_cache|smooth11|cache))?_r([123])',
            run.name)
        if not match:
            continue
        position, grid, mode, variant, repeat = match.groups()
        status = (run / 'status.txt').read_text().strip() if (run / 'status.txt').exists() else 'missing'
        timers = [json.loads(path.read_text()) for path in sorted(run.glob('performance_rank*.json'))]
        row = dict(position=position, grid=grid, mode=mode,
                   variant=variant or 'baseline',mg_vcycles=2 if variant=='mg2' else 1,
                   repeat=int(repeat), status=status,
                   rank_count=len(timers))
        if status != 'returncode=0' or len(timers) != 64:
            row['error'] = 'invalid_or_missing_timers'
            rows.append(row)
            continue
        counts = [len(t['steps']) for t in timers]
        row['measured_steps'] = min(counts)
        row['timer_wall_s'] = max(t['wall_seconds'] for t in timers)
        row['timer_wall_s_per_step'] = row['timer_wall_s'] / row['measured_steps']
        # The input writes a history row every step. Remove the timer's output
        # section rank by rank before taking the slowest rank.
        row['timer_no_output_wall_s'] = max(t['wall_seconds']-t['seconds']['output']
                                             for t in timers)
        row['timer_no_output_wall_s_per_step'] = row['timer_no_output_wall_s']/row['measured_steps']
        critical_rank=max(timers,key=lambda t:t['wall_seconds']-t['seconds']['output'])
        row['critical_rank'] = critical_rank['rank']
        for key in timers[0]['seconds']:
            values = [t['seconds'][key] for t in timers]
            row[f'{key}_max_s'] = max(values)
            row[f'{key}_median_s'] = float(np.median(values))
        row['fld_solve_wall_fraction'] = (critical_rank['seconds']['fld_solve'] /
                                          row['timer_no_output_wall_s'])
        row['newton_iter_per_measured_step'] = float(np.median([
            sum(s['newton_iterations'] for s in t['steps']) / len(t['steps'])
            for t in timers]))
        row['max_newton_l2'] = max(s['newton_l2'] for t in timers for s in t['steps'])
        row['all_newton_converged'] = all(s['newton_reason'] == 'converged'
                                      for t in timers for s in t['steps'])
        fg = re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)',
                        (run / 'mpi-0.log').read_text())
        row['fgmres_total_all_steps'] = sum(int(k) for k, _ in fg)
        row['fgmres_solve_count'] = len(fg)
        row['fgmres_per_all_step'] = row['fgmres_total_all_steps'] / 120
        row['fgmres_first12_per_step'] = (sum(int(k) for k, _ in fg[:12]) / 12
                                           if len(fg) == 120 else float('nan'))
        row['fgmres_last12_per_step'] = (sum(int(k) for k, _ in fg[-12:]) / 12
                                          if len(fg) == 120 else float('nan'))
        row['max_linear_residual'] = max(float(v) for _, v in fg) if fg else float('nan')
        snapshots=sorted(run.glob('*.fields.*.athdf'))
        if len(snapshots)==2:
            initial_e,initial_min,initial_t=snapshot_stats(snapshots[0])
            final_e,final_min,final_t=snapshot_stats(snapshots[1])
            row['energy_relative_drift']=(final_e-initial_e)/initial_e
            row['min_Er']=min(initial_min,final_min)
            row['final_time']=final_t
        else:
            row['energy_relative_drift']=float('nan')
            row['min_Er']=float('nan')
            row['final_time']=float('nan')
        valid=(row['measured_steps'] == 115 and row['all_newton_converged']
               and len(fg) >= 120 and row['max_linear_residual'] < 1e-10
               and abs(row['final_time']-.03)<1e-12
               and abs(row['energy_relative_drift'])<1e-12
               and row['min_Er']>0)
        row['error'] = '' if valid else 'step_newton_solve_or_residual'
        rows.append(row)
    if not rows:
        raise RuntimeError('no profile runs')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('total', len(rows), 'valid', sum(not r['error'] for r in rows))


if __name__ == '__main__':
    main()
