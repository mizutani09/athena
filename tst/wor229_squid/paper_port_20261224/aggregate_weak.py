#!/usr/bin/env python3
"""Reaggregate the fixed SQUID trio receipts for paper time and memory tables."""
import csv
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AGG = ROOT / 'results/aggregate'
RAW = ROOT / 'results/raw'
NODES = (1, 2, 4, 8, 16, 32, 64)
VARIANTS = ('hd', 'mhd', 'mhd_fld')
SOURCE = '54494e9ee31c8abf87e2a7b9429748516383dd5d'
INPUT = '36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012'
BINARIES = {
    'hd': '44d6528d984b993efe80e7c66b116e8e81d93082a87daff5aee9141700544a4b',
    'mhd': '7866b0b3c4dc788438ec6903b937c12eea2d9b99f5c3a9bec9644c61e2445259',
    'mhd_fld': 'fc1a91daf9c51b7870030a79f62fd6e2dbf50a0cb5df558a654aa7a404bd7121',
}
FG = re.compile(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([\d.eE+-]+)')
NR = re.compile(r'\[NR\] status=converged .*? cycle=(\d+)')


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def stats(values):
    vals = sorted(float(v) for v in values)
    q1, _, q3 = quantiles(vals, n=4, method='inclusive')
    return median(vals), q1, q3


def timed_solver(stdout):
    pending = []
    by_cycle = {}
    for line in stdout.splitlines():
        fg = FG.search(line)
        if fg:
            pending.append((int(fg.group(1)), float(fg.group(2))))
        nr = NR.search(line)
        if nr:
            cycle = int(nr.group(1))
            if cycle in by_cycle:
                raise ValueError(f'duplicate converged cycle {cycle}')
            by_cycle[cycle] = pending
            pending = []
    if set(by_cycle) != set(range(91)) or pending:
        raise ValueError(f'expected cycles 0..90, got {sorted(by_cycle)}; pending={len(pending)}')
    timed = [item for cycle in range(1, 91) for item in by_cycle[cycle]]
    if len(timed) < 90:
        raise ValueError(f'only {len(timed)} timed FGMRES solves')
    return len(timed), sum(n for n, _ in timed), max(res for _, res in timed)


def main():
    source = read(AGG / 'trio64_combined_runs.csv')
    jobmeta = {r['job']: r for name in ('series64_jobs.csv', 'trio64_jobs.csv')
               for r in read(AGG / name)}
    allrank_path = HERE / 'weak_allrank_runs.csv'
    allrank = { (r['job'], r['variant']): r for r in read(allrank_path) } if allrank_path.exists() else {}
    if len(source) != 420 or len(jobmeta) != 140:
        raise ValueError('expected 420 valid variant records and 140 complete jobs')
    runs = []
    for r in source:
        nodes = int(r['nodes'])
        job, variant = r['job'], r['variant']
        if nodes not in NODES or variant not in VARIANTS or int(r['timed_steps']) != 90:
            raise ValueError(f'invalid group: {job} {variant}')
        prefix, jobid = job.split('_0:')
        archive = RAW / f'{prefix}_{jobid.split(".")[0]}_receipt.tar.gz'
        with tarfile.open(archive, 'r:gz') as tar:
            root = f'{job}/{variant}'
            metric = json.load(tar.extractfile(f'{root}/performance_rank0.json'))
            if metric['warmup'] != 1 or len(metric['steps']) != 90:
                raise ValueError(f'bad timed window: {archive} {variant}')
            stdout = tar.extractfile(f'{root}/stdout.log').read().decode()
            fgmres_calls, fgmres_iterations, true_residual = (
                timed_solver(stdout) if variant == 'mhd_fld' else (0, 0, ''))
        elapsed = float(r['seconds_per_step'])
        ar = allrank.get((job, variant), {})
        runs.append(dict(job=job, nodes=nodes, ranks=64*nodes, variant=variant,
                         source_commit=SOURCE, input_sha256=INPUT, binary_sha256=BINARIES[variant],
                         start_local=jobmeta[job]['start_local'], job_node_hours=jobmeta[job]['node_hours'],
                         warmup_steps=1, timed_steps=90, complete_step_seconds=elapsed,
                         throughput_mzone_s_rank=64**3/elapsed/1e6,
                         explicit_integrator_seconds_per_step=float(r['explicit_integrator_seconds_per_step']),
                         fld_solve_seconds_per_step=float(r['fld_solve_seconds_per_step']),
                         fld_fraction=(float(r['fld_solve_seconds_per_step'])/elapsed
                                       if variant == 'mhd_fld' else ''),
                         max_newton_iterations=int(r['max_newton_iterations']),
                         timed_fgmres_calls=fgmres_calls,
                         timed_fgmres_iterations_total=fgmres_iterations,
                         timed_fgmres_iterations_per_call=(fgmres_iterations/fgmres_calls
                                                           if fgmres_calls else ''),
                         max_timed_fgmres_true_relative_residual=true_residual,
                         rank0_rss_kb=int(r['rank0_rss_kb']),
                         allrank_count=ar.get('allrank_count', ''),
                         max_rank_complete_step_seconds=ar.get('max_rank_complete_step_seconds', ''),
                         max_rank_rss_kb=ar.get('max_rank_rss_kb', ''),
                         rank0_vs_max_time_percent=(100*(float(ar['max_rank_complete_step_seconds'])/elapsed-1)
                                                    if ar.get('max_rank_complete_step_seconds') else '')))
    paired = defaultdict(dict)
    for r in runs:
        paired[r['job']][r['variant']] = r
    if any(set(x) != set(VARIANTS) for x in paired.values()):
        raise ValueError('incomplete trio among valid jobs')
    pair_rows = []
    for job, by_variant in sorted(paired.items()):
        mhd = by_variant['mhd']['complete_step_seconds']
        fld = by_variant['mhd_fld']['complete_step_seconds']
        pair_rows.append(dict(job=job, nodes=by_variant['mhd']['nodes'],
                              start_local=by_variant['mhd']['start_local'],
                              mhd_seconds_per_step=mhd, mhd_fld_seconds_per_step=fld,
                              paired_fld_over_mhd=fld/mhd,
                              difference_seconds_per_step=fld-mhd))
    summary = []
    for nodes in NODES:
        ratio_of_medians = (median(r['complete_step_seconds'] for r in runs
                                   if r['nodes']==nodes and r['variant']=='mhd_fld') /
                            median(r['complete_step_seconds'] for r in runs
                                   if r['nodes']==nodes and r['variant']=='mhd'))
        paired_ratios = [r['paired_fld_over_mhd'] for r in pair_rows if r['nodes']==nodes]
        paired_mid, paired_q1, paired_q3 = stats(paired_ratios)
        for variant in VARIANTS:
            group = [r for r in runs if r['nodes']==nodes and r['variant']==variant]
            if len(group) != 20:
                raise ValueError(f'not 20 runs: {nodes} {variant}')
            t, tq1, tq3 = stats(r['complete_step_seconds'] for r in group)
            rate, rq1, rq3 = stats(r['throughput_mzone_s_rank'] for r in group)
            base = median(r['complete_step_seconds'] for r in runs
                          if r['nodes']==1 and r['variant']==variant)
            rss = [int(r['max_rank_rss_kb']) for r in group if r['max_rank_rss_kb']!='']
            summary.append(dict(nodes=nodes, ranks=64*nodes, variant=variant, complete_runs=20,
                                median_complete_step_seconds=t, q1_complete_step_seconds=tq1,
                                q3_complete_step_seconds=tq3,
                                median_throughput_mzone_s_rank=rate,
                                q1_throughput_mzone_s_rank=rq1, q3_throughput_mzone_s_rank=rq3,
                                weak_efficiency=base/t,
                                ratio_of_medians_fld_over_mhd=(ratio_of_medians if variant=='mhd_fld' else ''),
                                median_paired_fld_over_mhd=(paired_mid if variant=='mhd_fld' else ''),
                                q1_paired_fld_over_mhd=(paired_q1 if variant=='mhd_fld' else ''),
                                q3_paired_fld_over_mhd=(paired_q3 if variant=='mhd_fld' else ''),
                                allrank_rss_covered_runs=len(rss),
                                median_max_rank_rss_kb=(median(rss) if rss else ''),
                                maximum_max_rank_rss_kb=(max(rss) if rss else '')))
    write(HERE / 'weak_runs.csv', runs)
    write(HERE / 'weak_pairs.csv', pair_rows)
    write(HERE / 'weak_summary.csv', summary)
    print('420 run rows, 140 paired jobs, 21 summary groups')


if __name__ == '__main__':
    main()
