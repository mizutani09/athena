#!/usr/bin/env python3
"""Regenerate all WOR-221 PDF/PNG figures from committed reduced CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(fig, out, stem):
    fig.savefig(out / f'{stem}.pdf')
    fig.savefig(out / f'{stem}.png', dpi=180)
    plt.close(fig)


def convergence(out):
    rows = read(out / 'convergence_history.csv')
    colors = {64: '#1b9e77', 128: '#d95f02', 256: '#7570b3'}
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.1), sharex='row',
                             constrained_layout=True)
    for row_idx, layout in enumerate(('uniform', 'amr')):
        for n in (64, 128, 256):
            for method in ('none', 'mg'):
                group = [r for r in rows if r['layout'] == layout and
                         int(r['finest_n']) == n and r['method'] == method]
                style = '-' if method == 'none' else '--'
                label = rf'$N_{{x,\mathrm{{fine}}}}={n}$, ' + ('no PC' if method == 'none' else 'MG')
                for col, field in enumerate(('error_analytic_be', 'error_discrete',
                                             'true_residual_volume')):
                    axes[row_idx, col].semilogy(
                        [int(r['iteration']) for r in group],
                        [max(float(r[field]), 1e-16) for r in group],
                        linestyle=style, color=colors[n],
                        marker='o' if method == 'none' else 's',
                        markevery=max(1, len(group)//9), markersize=2.4,
                        label=label)
    for col, title in enumerate(('Error to analytic BE profile',
                                 'Error to converged discrete field',
                                 'True relative residual')):
        axes[0, col].set_title(title)
    axes[0, 0].set_ylabel('Uniform: relative $L_2$')
    axes[1, 0].set_ylabel('AMR: relative $L_2$')
    for ax in axes[1, :]:
        ax.set_xlabel('FGMRES iterations')
    for ax in axes.ravel():
        ax.grid(alpha=.2, which='both')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3,
               frameon=False, fontsize=8)
    save(fig, out, 'wor221_convergence_six_panel')


def restart(out):
    rows = read(out / 'restart_summary.csv')
    panels = [('iterations_per_solve', 'FGMRES iterations per solve'),
              ('timestep_wall_per_step', 'Measured timestep wall time (s)'),
              ('peak_rank_rss_mib', 'Peak memory per rank (MiB)'),
              ('true_relative_residual', 'Final true relative residual')]
    for problem in sorted({r['problem'] for r in rows}):
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.2), constrained_layout=True)
        for pc, style, color in [('none', 'o-', '#1f77b4'),
                                 ('mg_vcycle', 's--', '#d95f02')]:
            group = sorted([r for r in rows if r['problem'] == problem and
                            r['preconditioner'] == pc and int(r['success']) > 0],
                           key=lambda r: int(r['restart']))
            for ax, (field, title) in zip(axes.flat, panels):
                if not group:
                    continue
                x = [int(r['restart']) for r in group]
                y = [float(r[field + '_median']) for r in group]
                lower = [max(0, v-float(r[field + '_min'])) for v, r in zip(y, group)]
                upper = [max(0, float(r[field + '_max'])-v) for v, r in zip(y, group)]
                ax.errorbar(x, y, yerr=[lower, upper], fmt=style, capsize=2,
                            color=color, label='No PC' if pc == 'none' else 'MG V-cycle')
                ax.set_ylabel(title)
                ax.set_xlabel('FGMRES restart length')
                ax.set_xticks([4, 8, 16, 20, 32, 64])
                ax.grid(alpha=.2)
        axes[1, 1].set_yscale('log')
        if problem == 'practical':
            axes[0, 0].set_yscale('log')
            failed = sorted([r for r in rows if r['problem'] == problem and
                             r['preconditioner'] == 'none' and int(r['success']) == 0],
                            key=lambda r: int(r['restart']))
            if failed:
                axes[0, 0].plot([int(r['restart']) for r in failed],
                                [400 for _ in failed], 'x', color='#1f77b4',
                                label='No PC: cap reached')
                axes[0, 1].text(.08, .87, 'No PC: no accepted step',
                                transform=axes[0, 1].transAxes, color='#1f77b4')
                axes[1, 1].plot([int(r['restart']) for r in failed],
                                [float(r['cap_true_residual_median']) for r in failed],
                                'x', color='#1f77b4', label='No PC at cap')
        axes[0, 0].legend(fontsize=8, frameon=False)
        save(fig, out, f'wor221_restart_{problem}')


def spatial(out):
    rows = read(out / 'amr_spatial_iteration_error.csv')
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.0), sharey=True,
                             constrained_layout=True)
    for ax, method in zip(axes, ('none', 'mg')):
        for iteration in sorted({int(r['iteration']) for r in rows
                                 if r['method'] == method}):
            group = [r for r in rows if r['method'] == method and
                     int(r['iteration']) == iteration]
            ax.semilogy([float(r['x']) for r in group],
                        [max(float(r['rms_error']), 1e-17) for r in group],
                        label=f'{iteration} iterations')
        for interface in (.25, .75):
            ax.axvline(interface, color='.3', ls=':', lw=1)
        ax.set_title('FGMRES ' + ('without PC' if method == 'none' else '+ MG'))
        ax.set_xlabel('$x$ (code units)')
        ax.set_xlim(0, 1)
        ax.grid(alpha=.2, which='both')
        ax.legend(fontsize=7, frameon=False, ncol=2)
    axes[0].set_ylabel('RMS error to strict discrete field')
    save(fig, out, 'wor221_amr_spatial_history')


def fixed_time(out):
    rows = read(out / 'fixed_physical_time_spatial_error.csv')
    fig, ax = plt.subplots(figsize=(4.5, 3.2), constrained_layout=True)
    for layout, color in [('uniform', '#1b9e77'), ('amr', '#d95f02')]:
        group = sorted([r for r in rows if r['layout'] == layout],
                       key=lambda r: int(r['finest_n']))
        n = [int(r['finest_n']) for r in group]
        label = 'AMR' if layout == 'amr' else 'Uniform'
        ax.loglog(n, [float(r['error_be']) for r in group], 'o-',
                  color=color, label=f'{label}: analytic BE')
        ax.loglog(n, [float(r['error_continuous']) for r in group], 's--',
                  color=color, label=f'{label}: continuous time')
    ax.loglog([64, 256], [.0008, .0008/16], ':', color='0.4',
              label='$N_x^{-2}$ guide')
    ax.xaxis.set_major_locator(ticker.FixedLocator([64, 128, 256]))
    ax.xaxis.set_major_formatter(ticker.FixedFormatter(['64', '128', '256']))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel('Finest $N_x$ at fixed physical time')
    ax.set_ylabel('Relative $L_2$ error')
    ax.grid(alpha=.2, which='both')
    ax.legend(fontsize=7, frameon=False)
    save(fig, out, 'wor221_fixed_time_spatial_error')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv_dir', type=Path)
    a = p.parse_args()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
                         'pdf.fonttype': 42, 'axes.linewidth': .8,
                         'lines.linewidth': 1.35})
    convergence(a.csv_dir)
    restart(a.csv_dir)
    spatial(a.csv_dir)
    fixed_time(a.csv_dir)


if __name__ == '__main__':
    main()
