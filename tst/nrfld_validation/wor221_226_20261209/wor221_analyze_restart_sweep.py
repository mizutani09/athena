#!/usr/bin/env python3
"""Reduce five-launch XD restart sweeps and draw separate cost panels."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LINE = re.compile(r'\[LINEAR_FGMRES\] (.*)')
FIELD = re.compile(r'(\w+)=([^\s]+)')
CASE = re.compile(r'(uniform|amr|varcoeff|practical)_(none|mg_vcycle)_r(\d+)_rep(\d+)')


def fields(line):
    return dict(FIELD.findall(line))


def one(directory):
    match = CASE.fullmatch(directory.name)
    if not match:
        return None
    case, pc, width, repeat = match.groups()
    row = dict(problem=case, preconditioner=pc, restart=int(width),
               repeat=int(repeat), exit_code=int((directory / 'exit_code.txt').read_text()))
    if row['exit_code']:
        row['failure'] = 'nonzero_exit'
        out = (directory / 'stdout.log').read_text()
        failed_solves = [fields(m.group(1)) for m in LINE.finditer(out)]
        if failed_solves:
            row['last_logged_iterations'] = int(failed_solves[-1]['iterations'])
            row['last_logged_true_relative_residual'] = float(
                failed_solves[-1]['relative_residual'])
        return row
    out = (directory / 'stdout.log').read_text()
    bad = ('FATAL ERROR', 'accepted_relaxed', 'backtracking_exhausted')
    if any(word in out for word in bad):
        row['failure'] = 'fatal_or_relaxed'
        return row
    solves = []
    pending = []
    converged_steps = []
    for line in out.splitlines():
        found = LINE.search(line)
        if found:
            pending.append(fields(found.group(1)))
        if line.startswith('[NR] status=converged'):
            state = fields(line)
            cycle = int(state['cycle'])
            converged_steps.append(state)
            if cycle >= 1:
                solves.extend(pending)
            pending = []
    if not solves:
        row['failure'] = 'missing_solve'
        return row
    if any(s.get('precision_floor_accept') != '0' or
           s.get('inexact_accept') != '0' or
           s.get('stagnation_stop') != '0' or
           s.get('roundoff_accepted') != '0' or
           s.get('breakdown') != '0' for s in solves):
        row['failure'] = 'exceptional_acceptance'
        return row
    js = [json.loads(p.read_text()) for p in sorted((directory / 'output').glob('performance_rank*.json'))]
    if len(js) != 8 or any(len(j['steps']) < 1 for j in js):
        row['failure'] = 'missing_rank_timer'
        return row
    if any(step['newton_reason'] != 'converged' for j in js for step in j['steps']):
        row['failure'] = 'newton_not_converged'
        return row
    resources = []
    for p in directory.glob('resources_rank*.txt'):
        m = re.search(r'maxrss_kb=(\d+)', p.read_text())
        if m:
            resources.append(int(m.group(1)))
    if len(resources) != 8:
        row['failure'] = 'missing_memory_receipt'
        return row
    iterations = sum(int(s['iterations']) for s in solves)
    cycles = sum(math.ceil(int(s['iterations']) / int(width)) for s in solves)
    nsteps = len(js[0]['steps'])
    if any(len(j['steps']) != nsteps for j in js):
        row['failure'] = 'inconsistent_step_count'
        return row
    input_text = (directory / 'input.used').read_text()
    nlim = int(re.search(r'(?m)^nlim\s*=\s*(\d+)', input_text).group(1))
    fixed = re.search(r'(?m)^fixed_dt\s*=\s*([\d.eE+-]+)', input_text)
    if fixed is None:
        fixed = re.search(r'(?m)^dt\s*=\s*([\d.eE+-]+)',
                          input_text.split('<problem>')[1])
    expected_time = nlim * float(fixed.group(1))
    if not converged_steps:
        row['failure'] = 'missing_final_time'
        return row
    final_state = converged_steps[-1]
    final_cycle = int(final_state['cycle']) + 1
    final_time = float(final_state['time']) + float(final_state['dt'])
    if final_cycle != nlim or abs(final_time-expected_time) > max(1e-14, 1e-10*expected_time):
        row['failure'] = 'wrong_final_time'
        return row
    row.update(failure='', solves=len(solves), measured_steps=nsteps,
               final_time=final_time, expected_time=expected_time,
               iterations=iterations, iterations_per_solve=iterations/len(solves),
               restarts=cycles-len(solves), matvecs=iterations+cycles,
               mg_vcycles=sum(int(s['iterations'])*int(s['mg_vcycles'])
                              for s in solves) if pc == 'mg_vcycle' else 0,
               true_relative_residual=max(float(s['relative_residual']) for s in solves),
               linear_wall_seconds=sum(float(s['linear_wall_seconds']) for s in solves),
               linear_wall_per_step=sum(float(s['linear_wall_seconds']) for s in solves)/nsteps,
               implicit_wall_seconds=max(j['seconds']['fld_solve'] for j in js),
               implicit_wall_per_step=max(j['seconds']['fld_solve'] for j in js)/nsteps,
               timestep_wall_seconds=max(j['wall_seconds'] for j in js),
               timestep_wall_per_step=max(j['wall_seconds'] for j in js)/nsteps,
               peak_rank_rss_mib=max(resources)/1024,
               fgmres_workspace_mib=max(int(s['workspace_bytes']) for s in solves)/1048576,
               newton_iterations=max(step['newton_iterations'] for j in js for step in j['steps']),
               newton_max=max(step['newton_max'] for j in js for step in j['steps']),
               measured_dt=max(step['dt'] for j in js for step in j['steps']))
    if not re.search(r'Terminating on cycle limit|Terminating on time limit', out):
        row['failure'] = 'unexpected_termination'
    return row


def grouped(rows):
    summary = []
    for key in sorted({(r['problem'], r['preconditioner'], r['restart']) for r in rows}):
        cases = [r for r in rows if (r['problem'], r['preconditioner'], r['restart']) == key]
        good = [r for r in cases if not r['failure']]
        cap_failures = [r for r in cases if r['exit_code'] == 134 and
                        r.get('last_logged_iterations') == 400]
        out = dict(problem=key[0], preconditioner=key[1], restart=key[2],
                   launches=len(cases), success=len(good),
                   cap_failures=len(cap_failures),
                   cap_true_residual_median=median(
                       r['last_logged_true_relative_residual'] for r in cap_failures)
                       if cap_failures else float('nan'))
        for field in ('iterations', 'iterations_per_solve', 'restarts', 'matvecs', 'mg_vcycles',
                      'true_relative_residual', 'linear_wall_seconds',
                      'linear_wall_per_step', 'implicit_wall_seconds',
                      'implicit_wall_per_step', 'timestep_wall_seconds',
                      'timestep_wall_per_step',
                      'peak_rank_rss_mib', 'fgmres_workspace_mib',
                      'newton_iterations', 'newton_max', 'measured_dt',
                      'final_time'):
            vals = [r[field] for r in good]
            out[field + '_median'] = median(vals) if vals else float('nan')
            out[field + '_min'] = min(vals) if vals else float('nan')
            out[field + '_max'] = max(vals) if vals else float('nan')
        summary.append(out)
    return summary


def plot(summary, folder):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
                         'pdf.fonttype': 42, 'axes.linewidth': .8,
                         'lines.linewidth': 1.35})
    for problem in sorted({r['problem'] for r in summary}):
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.2), constrained_layout=True)
        panels = [('iterations_per_solve', 'FGMRES iterations per solve'),
                  ('timestep_wall_per_step', 'Measured timestep wall time (s)'),
                  ('peak_rank_rss_mib', 'Peak memory per rank (MiB)'),
                  ('true_relative_residual', 'Final true relative residual')]
        for pc, style, color in [('none', 'o-', '#1f77b4'),
                                 ('mg_vcycle', 's--', '#d95f02')]:
            subset = sorted([r for r in summary if r['problem'] == problem and
                             r['preconditioner'] == pc and r['success'] > 0],
                            key=lambda r: r['restart'])
            for ax, (field, label) in zip(axes.flat, panels):
                if not subset:
                    continue
                x = [r['restart'] for r in subset]
                y = [r[field + '_median'] for r in subset]
                lo = [max(0., yv-r[field + '_min']) for yv, r in zip(y, subset)]
                hi = [max(0., r[field + '_max']-yv) for yv, r in zip(y, subset)]
                ax.errorbar(x, y, yerr=[lo, hi], fmt=style, capsize=2,
                            color=color, label='No PC' if pc == 'none' else 'MG V-cycle')
                ax.set_ylabel(label)
                ax.set_xlabel('FGMRES restart length')
                ax.set_xticks([4, 8, 16, 20, 32, 64])
                ax.grid(alpha=.2)
        axes[1, 1].set_yscale('log')
        if problem == 'practical':
            axes[0, 0].set_yscale('log')
            failed = sorted([r for r in summary if r['problem'] == problem and
                             r['preconditioner'] == 'none' and r['success'] == 0],
                            key=lambda r: r['restart'])
            if failed:
                axes[0, 0].plot([r['restart'] for r in failed],
                                [400 for _ in failed], 'x', color='#1f77b4',
                                label='No PC: cap reached')
                axes[0, 1].text(.08, .87, 'No PC: no accepted step',
                                transform=axes[0, 1].transAxes, color='#1f77b4')
                axes[1, 1].plot(
                    [r['restart'] for r in failed],
                    [r['cap_true_residual_median'] for r in failed],
                    'x', color='#1f77b4', label='No PC at cap')
        axes[0, 0].legend(fontsize=8, frameon=False)
        fig.savefig(folder / f'wor221_restart_{problem}.pdf')
        fig.savefig(folder / f'wor221_restart_{problem}.png', dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    candidates = list(a.raw.glob('restart_*_*/runs/*')) + list(
        a.raw.glob('practical_*/runs/*'))
    for run in sorted(candidates):
        if run.is_dir() and (run / 'exit_code.txt').exists():
            row = one(run)
            if row:
                rows.append(row)
    if not rows:
        raise RuntimeError(f'no completed runs: {a.raw}')
    for filename, data in [('restart_launches.csv', rows),
                           ('restart_summary.csv', grouped(rows))]:
        keys = sorted({k for row in data for k in row})
        with (a.out / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    plot(grouped(rows), a.out)
    print(len(rows), 'launches; failures:',
          [(r['problem'], r['preconditioner'], r['restart'], r['repeat'], r['failure'])
           for r in rows if r['failure']])


if __name__ == '__main__':
    main()
