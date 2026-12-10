#!/usr/bin/env python3
"""Summarize all ranks and all arms of the XD WOR-227 tolerance trial."""
import argparse
import json
import re
import statistics
from pathlib import Path


def history(path):
    return [[float(v) for v in line.split()] for line in path.read_text().splitlines()
            if line and not line.startswith('#')]


def fgmres(log):
    lines = [s for s in log.splitlines() if s.startswith('[LINEAR_FGMRES]')]
    iterations = [int(re.search(r'\biterations=(\d+)', s).group(1)) for s in lines]
    residuals = [float(re.search(r'\brelative_residual=([+\-\deE.]+)', s).group(1))
                 for s in lines]
    reductions = [int(re.search(r'\breduction_calls=(\d+)', s).group(1)) for s in lines]
    return iterations, residuals, reductions


def main():
    p = argparse.ArgumentParser()
    p.add_argument('job_dir', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--ranks', type=int, default=128)
    args = p.parse_args()
    job = args.job_dir
    if (job / 'complete').read_text().strip() != 'PASS':
        raise RuntimeError('Job has no PASS marker')
    out = {'job': job.name, 'arms': {}, 'history_differences': {}}
    arm_hist = {}
    for arm in ('A1', 'B1', 'B2', 'A2'):
        d = job / arm
        perf_files = sorted(d.glob('performance_rank*.json'))
        if len(perf_files) != args.ranks:
            raise RuntimeError(f'{arm}: expected {args.ranks} rank records, got {len(perf_files)}')
        records = [json.loads(f.read_text()) for f in perf_files]
        if set(r['rank'] for r in records) != set(range(args.ranks)):
            raise RuntimeError(f'{arm}: duplicate or missing rank')
        logs = (d / 'stdout.log').read_text()
        iters, residuals, reductions = fgmres(logs)
        if len(iters) < 20 or len(iters) != len(residuals):
            raise RuntimeError(f'{arm}: incomplete FGMRES records')
        if logs.count('[NR] status=converged') < 20:
            raise RuntimeError(f'{arm}: nonlinear convergence failure')
        hst = list(d.glob('*.hst'))
        if len(hst) != 1:
            raise RuntimeError(f'{arm}: expected one history file')
        arm_hist[arm] = history(hst[0])
        times = {key: [r['seconds'][key] for r in records]
                 for key in records[0]['seconds']}
        out['arms'][arm] = {
            'start': (d / 'start_time.txt').read_text().strip(),
            'end': (d / 'end_time.txt').read_text().strip(),
            'wall_max_s': max(r['wall_seconds'] for r in records),
            'wall_median_rank_s': statistics.median(r['wall_seconds'] for r in records),
            'seconds_max_rank_by_component': {k: max(v) for k, v in times.items()},
            'fld_solve_max_s': max(times['fld_solve']),
            'fgmres_calls': len(iters),
            'fgmres_iterations': sum(iters),
            'fgmres_iterations_by_call': iters,
            'fgmres_reduction_calls': sum(reductions),
            'true_linear_residual_max': max(residuals),
            'newton_iterations': sum(s['newton_iterations'] for s in records[0]['steps']),
            'newton_max_final_residual': max(s['newton_max'] for s in records[0]['steps']),
            'history_rows': len(arm_hist[arm]),
            'coscheduled_before': (d / 'coscheduled_before.txt').read_text().splitlines(),
            'coscheduled_after': (d / 'coscheduled_after.txt').read_text().splitlines(),
        }
        resource_files = sorted(d.glob('resources_rank*.txt'))
        if resource_files:
            if len(resource_files) != args.ranks:
                raise RuntimeError(f'{arm}: incomplete per-rank resource files')
            out['arms'][arm]['peak_rank_rss_kb'] = max(
                int(re.search(r'\bmaxrss_kb=(\d+)', f.read_text()).group(1))
                for f in resource_files)
    ref = arm_hist['A1']
    for arm, rows in arm_hist.items():
        if len(rows) != len(ref) or any(len(a) != len(b) for a, b in zip(rows, ref)):
            raise RuntimeError(f'{arm}: history shape differs')
        out['history_differences'][arm] = [max(abs(a[i] - b[i]) for a, b in zip(rows, ref))
                                          for i in range(len(ref[0]))]
    a = statistics.median(out['arms'][arm]['fld_solve_max_s'] for arm in ('A1', 'A2'))
    b = statistics.median(out['arms'][arm]['fld_solve_max_s'] for arm in ('B1', 'B2'))
    out['fld_B_over_A'] = b / a
    a = statistics.median(out['arms'][arm]['wall_max_s'] for arm in ('A1', 'A2'))
    b = statistics.median(out['arms'][arm]['wall_max_s'] for arm in ('B1', 'B2'))
    out['wall_B_over_A'] = b / a
    content = json.dumps(out, indent=2, ensure_ascii=False) + '\n'
    if args.output:
        args.output.write_text(content)
    else:
        print(content)


if __name__ == '__main__':
    main()
