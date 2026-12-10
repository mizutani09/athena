#!/usr/bin/env python3
"""Compare fixed-Schur MG Richardson with FGMRES and production MG."""
import argparse
import csv
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from wor221_analyze_full_history import analytic, final_profile, weighted_relative


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def parse_mg_log(path):
    result = {}
    for line in path.read_text().splitlines():
        if not line.startswith('[WOR221_MG_RICHARDSON]'):
            continue
        fields = dict(re.findall(r'(\w+)=([^\s]+)', line))
        result[int(fields['iter'])] = fields
    return result


def parse_production(path):
    rows = []
    content = path.read_text()
    for line in content.splitlines():
        if line.startswith('[WOR221_PRODUCTION_MG]'):
            fields = dict(re.findall(r'(\w+)=([^\s]+)', line))
            rows.append(dict(solve=int(fields['solve']), cycle=int(fields['cycle']),
                             relative_defect=float(fields['relative_defect'])))
    nr = re.findall(r'\[NR\] status=converged iterations=(\d+)', content)
    if len(nr) != 1:
        raise RuntimeError(f'expected one converged physical NR step: {path}: {nr}')
    return rows, int(nr[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fgmres_history', type=Path)
    p.add_argument('fgmres_raw', type=Path)
    p.add_argument('mg_runs', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixed, production, summary = [], [], []
    with args.fgmres_history.open() as stream:
        for row in csv.DictReader(stream):
            fixed.append(dict(layout=row['layout'], n=int(row['finest_n']),
                              method='FGMRES no PC' if row['method'] == 'none'
                              else 'FGMRES + MG', iteration=int(row['iteration']),
                              true_residual_volume=float(row['true_residual_volume']),
                              error_discrete=float(row['error_discrete'])))
    for layout in ('uniform', 'amr'):
        for n in (64, 128, 256):
            stem = f'gaussian_{layout}_n{n}'
            case = args.mg_runs / stem
            ref, dt, spread = final_profile(args.fgmres_raw / stem / 'reference')
            assert spread < 1e-10
            data = np.loadtxt(case / 'diagnostic/history/mg_rank0.csv', delimiter=',')
            log = parse_mg_log(case / 'diagnostic/stdout.log')
            for iteration in sorted(log):
                cells = data[data[:, 1] == iteration]
                assert len(cells) > 0
                discrete = np.array([ref[round(float(x), 13)] for x in cells[:, 6]])
                volume = cells[:, 9]
                field = cells[:, 10] + cells[:, 11]
                contrast = analytic(cells[:, 6], np.cbrt(volume), dt, 'be') - 1.0
                fixed.append(dict(layout=layout, n=n,
                                  method='diagnostic MG Richardson',
                                  iteration=iteration,
                                  true_residual_volume=float(log[iteration]['true_volume']),
                                  error_discrete=weighted_relative(
                                      field, discrete, volume, contrast)))
            prod, nr = parse_production(case / 'production/stdout.log')
            for row in prod:
                production.append(dict(layout=layout, n=n, **row))
            first = [r for r in prod if r['solve'] == 1]
            prod_ref, prod_dt, prod_spread = final_profile(case / 'production')
            assert abs(prod_dt - dt) < 1e-13 and prod_spread < 1e-10
            initial = data[data[:, 1] == 0]
            volume = initial[:, 9]
            contrast = analytic(initial[:, 6], np.cbrt(volume), dt, 'be') - 1.0
            prod_field = np.array([prod_ref[round(float(x), 13)] for x in initial[:, 6]])
            strict_field = np.array([ref[round(float(x), 13)] for x in initial[:, 6]])
            diag_final = log[max(log)]
            summary.append(dict(layout=layout, n=n,
                                diagnostic_mg_cycles=max(log),
                                diagnostic_mg_final_true_residual=diag_final['true'],
                                diagnostic_mg_operator_applications=diag_final['algorithm_matvec'],
                                diagnostic_mg_vcycles=diag_final['preconditioner_calls'],
                                production_mg_first_solve_cycles=max(r['cycle'] for r in first),
                                production_mg_first_solve_own_defect=first[-1]['relative_defect'],
                                production_mg_total_vcycles=sum(max(r['cycle'] for r in prod
                                                                    if r['solve'] == s)
                                                                for s in set(r['solve'] for r in prod)),
                                production_mg_newton_iterations=nr,
                                production_final_error_to_strict=weighted_relative(
                                    prod_field, strict_field, volume, contrast)))
    write_csv(args.output / 'mg_fixed_schur_history.csv', fixed)
    write_csv(args.output / 'mg_production_own_defect_history.csv', production)
    write_csv(args.output / 'mg_comparison_summary.csv', summary)
    colors = {'FGMRES no PC': '#1b9e77', 'FGMRES + MG': '#d95f02',
              'diagnostic MG Richardson': '#7570b3'}
    styles = {'FGMRES no PC': '-', 'FGMRES + MG': '--',
              'diagnostic MG Richardson': ':'}
    for metric, ylabel, stem in (
            ('true_residual_volume', 'True relative residual',
             'mg_fixed_schur_residual'),
            ('error_discrete', 'Relative error to discrete field',
             'mg_fixed_schur_error')):
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.0), sharey=True,
                                 constrained_layout=True)
        for row, layout in enumerate(('uniform', 'amr')):
            for col, n in enumerate((64, 128, 256)):
                ax = axes[row, col]
                for method in colors:
                    group = sorted([r for r in fixed if r['layout'] == layout
                                    and r['n'] == n and r['method'] == method],
                                   key=lambda r: r['iteration'])
                    ax.semilogy([r['iteration'] for r in group],
                                [max(r[metric], 1e-16) for r in group],
                                color=colors[method], ls=styles[method],
                                lw=1.35, label=method)
                ax.set_title(f'{layout}, finest N={n}')
                ax.grid(alpha=.2, which='both')
                if row == 1:
                    ax.set_xlabel('FGMRES steps or MG V-cycles')
        axes[0, 0].set_ylabel(ylabel)
        axes[1, 0].set_ylabel(ylabel)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=3,
                   frameon=False, fontsize=8)
        fig.savefig(args.output / f'{stem}.pdf')
        fig.savefig(args.output / f'{stem}.png', dpi=170)
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.0), sharey=True,
                             constrained_layout=True)
    for row, layout in enumerate(('uniform', 'amr')):
        for col, n in enumerate((64, 128, 256)):
            group = [r for r in production if r['layout'] == layout
                     and r['n'] == n and r['solve'] == 1]
            axes[row, col].semilogy([r['cycle'] for r in group],
                                   [r['relative_defect'] for r in group],
                                   color='#1f77b4', lw=1.35)
            axes[row, col].set_title(f'{layout}, finest N={n}')
            axes[row, col].grid(alpha=.2, which='both')
            if row == 1:
                axes[row, col].set_xlabel('Production MG V-cycles, first solve')
    axes[0, 0].set_ylabel('MG hierarchy relative defect')
    axes[1, 0].set_ylabel('MG hierarchy relative defect')
    fig.savefig(args.output / 'mg_production_own_defect.pdf')
    fig.savefig(args.output / 'mg_production_own_defect.png', dpi=170)
    plt.close(fig)
    for row in summary:
        print(row)


if __name__ == '__main__':
    main()
