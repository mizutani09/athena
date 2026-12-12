#!/usr/bin/env python3
"""Reproduce the little-Pi accuracy and wall-time comparison from saved runs."""
import base64
import csv
import importlib.util
import json
import re
from pathlib import Path
from statistics import median

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
RAW = Path('/home/kosuke/simulation/wor216_littlepi_speed_20261212')
spec = importlib.util.spec_from_file_location('reference', HERE / 'analyze_highR_reference.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def csv_write(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def hdf_error(directory, ref128):
    files = sorted(directory.glob('*.fields.*.athdf'))
    assert files, directory
    l1 = l2 = volume = 0.
    linf = 0.
    min_er = float('inf')
    with h5py.File(files[-1]) as h:
        assert abs(float(h.attrs['Time']) - 3e-7) < 1e-14
        for b in range(len(h['Levels'])):
            er = np.asarray(h['user_out_var'][0, b])
            diff = er - reference.average_to_block(ref128, 128, h, b)
            v = np.prod([float(h[f'x{i}f'][b, 1] - h[f'x{i}f'][b, 0]) for i in (1, 2, 3)])
            l1 += float(np.abs(diff).sum() * v)
            l2 += float(np.square(diff).sum() * v)
            volume += float(diff.size * v)
            linf = max(linf, float(np.abs(diff).max()))
            min_er = min(min_er, float(er.min()))
    assert abs(volume - 3.0625) < 1e-8
    return dict(L1=l1 / volume, L2=(l2 / volume) ** .5, Linf=linf, min_Er=min_er)


def log_health(directory):
    log = (directory / 'mpi-0.log').read_text()
    nr = [(s, int(n)) for s, n in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)', log)
          if s != 'dt_zero_initialization']
    fg = [(int(n), float(res)) for n, res in re.findall(
        r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)', log)]
    assert len(nr) == 12 and all(s == 'converged' for s, _ in nr), directory
    assert fg and max(res for _, res in fg) <= 1e-10, directory
    hst = np.loadtxt(next(directory.glob('*.hst')), comments='#')
    return dict(Newton=sum(n for _, n in nr), FGMRES=sum(n for n, _ in fg),
                max_true_linear_residual=max(res for _, res in fg),
                Er_relative_drift=float(np.max(abs(hst[:, 11] - hst[0, 11])) / abs(hst[0, 11])),
                retries=log.count('[NR_TANGENTIAL_FULL_RETRY]'))


def main():
    OUT.mkdir(exist_ok=True)
    uniform = Path('/home/kosuke/simulation/wor216_highR_varcoeff10_20261212/uniform')
    ref128 = reference.uniform_array(uniform / 'n128', 128)
    saved = list(csv.DictReader((OUT / 'error_focus_n64_comparison_20261212.csv').open()))
    rows = []
    for name, directory in [('current_post0_mg2', None), ('cellavg_post0_mg2', None),
                            ('littlepi_post0_mg2', 'littlepi_post0_mg2'),
                            ('littlepi_post16_mg2', 'littlepi_post16_mg2'),
                            ('littlepi_post0_mg1', 'littlepi_post0_mg1'),
                            ('cellavg_post16_mg2', 'cellavg_pi_post16_mg2')]:
        if directory is None:
            old = next(x for x in saved if x['placement'] == 'outer' and
                       x['method'] == ('current' if name.startswith('current') else 'cellavg_pi'))
            row = dict(mode=name, L1=float(old['L1_vs_N128']), L2=float(old['L2_vs_N128']),
                       Linf=float(old['Linf_vs_N128']), min_Er=float(old['min_Er']),
                       Newton=int(old['Newton']), FGMRES=int(old['FGMRES']),
                       max_true_linear_residual=float(old['max_true_linear_residual']),
                       Er_relative_drift=float(old['Er_relative_drift']), retries=int(old['retries']))
        else:
            path = RAW / directory
            assert (path / 'status.txt').read_text().strip() == 'returncode=0'
            row = dict(mode=name, **hdf_error(path, ref128), **log_health(path))
        rows.append(row)
    csv_write('littlepi_speed_accuracy_20261212.csv', rows)

    timing = []
    modes = ['current_post0_mg2', 'littlepi_post0_mg2', 'cellavg_post0_mg2',
             'littlepi_post16_mg2', 'littlepi_post0_mg1']
    for mode in modes:
        for rep in range(1, 4):
            path = RAW / 'timing' / f'littlepi_timing_{mode}_rep{rep}_20261212'
            assert (path / 'status.txt').read_text().strip() == 'returncode=0', path
            health = log_health(path)
            match = re.search(r'wall_seconds=([0-9.]+)', (path / 'time.txt').read_text())
            timing.append(dict(mode=mode, replicate=rep, wall_with_startup_s=float(match.group(1)),
                               **health))
    csv_write('littlepi_speed_timing_raw_20261212.csv', timing)

    perf = []
    for mode in modes[:3]:
        for rep in range(1, 4):
            path = RAW / 'perf' / f'littlepi_perf_{mode}_rep{rep}_20261212'
            assert (path / 'status.txt').read_text().strip() == 'returncode=0', path
            data = [json.loads(p.read_text()) for p in path.glob('performance_rank*.json')]
            assert len(data) == 128 and all(d['warmup'] == 2 and len(d['steps']) == 10 for d in data)
            health = log_health(path)
            critical = max(data, key=lambda d: d['wall_seconds'])
            perf.append(dict(mode=mode, replicate=rep, critical_rank=critical['rank'],
                             loop_wall_10steps_s=critical['wall_seconds'],
                             loop_wall_per_step_s=critical['wall_seconds'] / 10,
                             fld_solve_critical_s=critical['seconds']['fld_solve'],
                             fld_solve_fraction=critical['seconds']['fld_solve'] / critical['wall_seconds'],
                             **health))
    csv_write('littlepi_speed_perf_raw_20261212.csv', perf)
    summary = []
    for mode in modes:
        tt = [t['wall_with_startup_s'] for t in timing if t['mode'] == mode]
        pp = [p['loop_wall_per_step_s'] for p in perf if p['mode'] == mode]
        summary.append(dict(mode=mode, wall_full_median_s=median(tt), wall_full_min_s=min(tt),
                            wall_full_max_s=max(tt), loop_step_median_s=median(pp) if pp else '',
                            loop_step_min_s=min(pp) if pp else '',
                            loop_step_max_s=max(pp) if pp else '',
                            L1=next((r['L1'] for r in rows if r['mode'] == mode), ''),
                            Newton=next((r['Newton'] for r in rows if r['mode'] == mode), ''),
                            FGMRES=next((r['FGMRES'] for r in rows if r['mode'] == mode), '')))
    csv_write('littlepi_speed_summary_20261212.csv', summary)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10,
                         'legend.fontsize': 8, 'lines.linewidth': 1.6, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    colors = {'current_post0_mg2': '#777777', 'littlepi_post0_mg2': '#2c74aa',
              'cellavg_post0_mg2': '#d37a25', 'littlepi_post16_mg2': '#68a4ca',
              'littlepi_post0_mg1': '#b394cf'}
    for mode in modes:
        s = next(x for x in summary if x['mode'] == mode)
        label = mode.replace('_', ' ')
        axes[0].errorbar(s['wall_full_median_s'] / 12, s['L1'] if s['L1'] else np.nan,
                         xerr=[[max(0, s['wall_full_median_s'] - s['wall_full_min_s']) / 12],
                               [max(0, s['wall_full_max_s'] - s['wall_full_median_s']) / 12]],
                         fmt='o', color=colors[mode], label=label)
        if s['loop_step_median_s']:
            axes[1].errorbar(s['loop_step_median_s'], s['L1'],
                             xerr=[[max(0, s['loop_step_median_s'] - s['loop_step_min_s'])],
                                   [max(0, s['loop_step_max_s'] - s['loop_step_median_s'])]],
                             fmt='o', color=colors[mode], label=label)
    for ax in axes:
        ax.set_yscale('log')
        ax.set_ylabel('Volume-weighted $E_r$ $L_1$ vs uniform N128')
        ax.grid(alpha=.25)
    axes[0].set_xlabel('Full job wall / 12 steps [s], median and range')
    axes[1].set_xlabel('Main loop wall / step [s], 2 warm-up steps excluded')
    axes[0].legend(loc='best', frameon=False)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'figure_littlepi_speed_accuracy_20261212.{ext}', dpi=180,
                    bbox_inches='tight')
    plt.close(fig)
    print('accuracy', rows)
    print('summary', summary)


if __name__ == '__main__':
    main()
