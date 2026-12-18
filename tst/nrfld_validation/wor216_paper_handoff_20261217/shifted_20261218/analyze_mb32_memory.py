#!/usr/bin/env python3
"""Analyse matched 32^3 MeshBlock memory runs without hiding exit failures."""
from __future__ import annotations

import argparse
import base64
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_shifted import analyse_snapshot, reference


GRIDS = ('u128', 's128_256', 'u256')
LABELS = {'u128': 'Uniform 128³', 's128_256': 'SMR 128³→256³',
          'u256': 'Uniform 256³'}
COLORS = {'u128': '#46739d', 's128_256': '#3b886e', 'u256': '#a85b39'}


def slurm_memory(path: Path) -> dict[str, dict]:
    result = {}
    if not path.exists():
        return result
    for row in csv.DictReader(path.open(), delimiter='|'):
        match = re.fullmatch(r'\d+\.([012])', row['JobID'])
        if match and row['MaxRSS'].endswith('K'):
            result[GRIDS[int(match[1])]] = dict(
                maxrss_gib=int(row['MaxRSS'][:-1]) / 1024**2,
                slurm_step=row['JobID'], slurm_state=row['State'])
    return result


def analyse(root: Path, results: Path) -> list[dict]:
    results.mkdir(parents=True, exist_ok=True)
    memory = slurm_memory(results / 'slurm_full.psv')
    refs0 = {n: reference(0, n) for n in (128, 256)}
    refs1 = {n: reference(120, n) for n in (128, 256)}
    rows = []
    for grid in GRIDS:
        run = root / 'full_runs' / grid
        snaps = sorted(run.glob('*.fields.*.athdf'))
        log = (run / 'mpi-0.log').read_text()
        errors = []
        row = dict(grid=grid, label=LABELS[grid],
                   exit_status=(run / 'status.txt').read_text().strip(),
                   post_exit_double_free='double free or corruption' in
                   (run / 'run.log').read_text())
        if len(snaps) != 2:
            errors.append('expected_two_snapshots')
        else:
            initial = analyse_snapshot(snaps[0], refs0)
            final = analyse_snapshot(snaps[-1], refs1)
            row.update(active_cells=final['active_cells'],
                       meshblocks=final['active_cells'] // 32**3,
                       initial_Linf=initial['Linf'],
                       L1=final['L1'], L2=final['L2'], Linf=final['Linf'],
                       final_time=final['time'], min_Er=final['min_Er'],
                       rho_Linf=final['rho_Linf'],
                       energy_drift=(final['energy'] - initial['energy']) /
                                    initial['energy'])
            if abs(final['time'] - .03) > 1e-12:
                errors.append('wrong_final_time')
            if final['min_Er'] <= 0 or final['rho_Linf'] > 1e-12:
                errors.append('positivity_or_static_medium_failed')
            if abs(row['energy_drift']) > 1e-12:
                errors.append('conservation_failed')
        nr = [(status, int(n)) for status, n in re.findall(
            r'\[NR\] status=(\w+) iterations=(\d+)', log)
              if status != 'dt_zero_initialization']
        fg = [(int(n), float(res)) for n, res in re.findall(
            r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)',
            log)]
        row.update(newton_steps=len(nr), fgmres_solves=len(fg),
                   fgmres_per_step=sum(n for n, _ in fg) / 120,
                   max_true_linear_residual=max(res for _, res in fg))
        if len(nr) != 120 or any(status != 'converged' for status, _ in nr):
            errors.append('newton_not_120_converged')
        if len(fg) != 120 or max(res for _, res in fg) >= 1e-10:
            errors.append('linear_not_120_converged')
        if 'Terminating on cycle limit' not in log or 'cycle=120' not in log:
            errors.append('cycle_limit_not_reached')
        timers = [json.loads(p.read_text()) for p in run.glob('performance_rank*.json')]
        row['timer_ranks'] = len(timers)
        if len(timers) == 64:
            measured = min(len(t['steps']) for t in timers)
            row.update(measured_steps=measured,
                       wall_s_per_step=max(t['wall_seconds'] -
                                           t['seconds']['output'] for t in timers) /
                                       measured,
                       fld_solve_s_per_step=max(t['seconds']['fld_solve']
                                                for t in timers) / measured)
            if measured != 115:
                errors.append('timer_steps_not_115')
        else:
            errors.append('missing_rank_timers')
        row.update(memory.get(grid, {}))
        if grid not in memory:
            errors.append('missing_slurm_memory')
        row['numerical_valid'] = not errors
        row['errors'] = ';'.join(errors)
        rows.append(row)
    with (results / 'mb32_memory_summary.csv').open('w', newline='') as f:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def report(rows: list[dict], root: Path) -> None:
    out = root / 'report'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                         'font.size': 9, 'axes.labelsize': 10,
                         'axes.linewidth': .8, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout='constrained')
    labels = [LABELS[r['grid']] for r in rows]
    colors = [COLORS[r['grid']] for r in rows]
    for ax, key, ylabel in zip(
            axes, ('active_cells', 'maxrss_gib', 'wall_s_per_step'),
            ('Active cells (millions)', 'Slurm step MaxRSS (GiB)',
             'Measured wall seconds / step')):
        vals = [r[key] / 1e6 if key == 'active_cells' else r[key] for r in rows]
        ax.bar(range(3), vals, color=colors, width=.68)
        ax.set_xticks(range(3), labels, rotation=25, ha='right')
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        for i, val in enumerate(vals):
            ax.text(i, val, f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    for suffix in ('pdf', 'png'):
        fig.savefig(out / f'mb32_memory_comparison.{suffix}', dpi=210,
                    bbox_inches='tight', pad_inches=.13)
    plt.close(fig)
    data = base64.b64encode((out / 'mb32_memory_comparison.png').read_bytes()).decode()
    body = '''<!doctype html><html lang="ja"><meta charset="utf-8">
<title>WOR-216 32³ MeshBlockのSMRメモリ比較</title>
<style>body{font-family:system-ui,sans-serif;max-width:1050px;margin:2em auto;
line-height:1.6;color:#222}img{width:100%}table{border-collapse:collapse;width:100%}
td,th{padding:.4em;border-bottom:1px solid #ddd;text-align:right}
td:first-child,th:first-child{text-align:left}</style>
<h1>WOR-216：32³ MeshBlockのメモリ比較</h1>
<p>XD2000の同じ1ノード、64 MPI ranks。周期[0,1]³、中央のGaussian輻射pulse、
ρ(x)=1/[1+0.5cos(2πx)]、固定flux limiter 1/3、opacity 4、HD固定、
Δt=0.00025×120、t=0.03。Solver閾値はいずれも10⁻¹⁰。
Uniform root128³、root128³に中央立方体[0.25,0.75]³の一段SMR、
Uniform 256³を同一binary・32³ cells/MeshBlockで比較した。</p>
<img alt="active cells, step MaxRSS, and wall time" src="data:image/png;base64,''' + data + '''">
<table><tr><th>Grid</th><th>Active cells</th><th>Blocks</th>
<th>Slurm step MaxRSS (GiB)</th><th>Wall s/step</th><th>Er L1</th>
<th>FGMRES/step</th><th>Numerical gate</th><th>MPI exit</th></tr>'''
    for r in rows:
        body += (f'<tr><td>{r["label"]}</td><td>{r["active_cells"]:,}</td>'
                 f'<td>{r["meshblocks"]}</td><td>{r["maxrss_gib"]:.2f}</td>'
                 f'<td>{r["wall_s_per_step"]:.4f}</td><td>{r["L1"]:.3e}</td>'
                 f'<td>{r["fgmres_per_step"]:.2f}</td><td>{r["numerical_valid"]}</td>'
                 f'<td>{r["exit_status"]}</td></tr>')
    coarse, smr, fine = rows
    body += (f'''</table><h2>読み取り</h2><p>SMRのactive cellsはUniform 256³の
{100*smr['active_cells']/fine['active_cells']:.1f}%、Slurm step MaxRSSは
{100*smr['maxrss_gib']/fine['maxrss_gib']:.1f}%であり、
メモリは{100*(1-smr['maxrss_gib']/fine['maxrss_gib']):.1f}%減った。
解析的BE cell-average参照に対するL1はSMR {smr['L1']:.3e}、
Uniform 256³ {fine['L1']:.3e}でSMRが
{100*(smr['L1']/fine['L1']-1):.1f}%大きい。
Uniform 128³ {coarse['L1']:.3e}との比較ではSMRのL1は
{coarse['L1']/smr['L1']:.2f}分の1となる。
ただし今回の実測wallはSMRがUniform 256³の
{smr['wall_s_per_step']/fine['wall_s_per_step']:.2f}倍で、速度上の優位はない。
メモリ値とwall値は各条件1 runの実測であり、統計的なばらつきは未評価。</p>'''
             '''<p>Wallは5-step warm-up後の115 stepから出力時間を除いた
最大rankの計測値。MaxRSSはSlurmによるMPI job stepの会計値であり、
各rankのpeak RSSではない。初期/final HDF、120回のNewton/FGMRES収束、
真の線形残差、Er正値、密度不変、Er保存性を数値gateとした。</p>
<p>2-stepと6-step pilotで記録されたSMRおよびUniform 256³のstep MaxRSSは、
各full runの値と0.5%以内で一致した。これらは同一条件の独立した
120-step反復ではなく、時間と出力回数が異なるためwall統計には使用しない。</p>
<p>今回のbinaryは物理時刻まで計算して最終HDFを出力した後、終了処理で
double-freeを出してMPI exit code 255となった。数値計算の完了と
プロセス終了の異常を区別して報告する。2-stepと6-step pilotでも再現した。
小規模gdb runは起動後に進まず中止したため、発生箇所は特定していない。
原因不明のまま正常終了とは扱わない。</p>
<p>Input、rank logs、HDF、binary/input SHA、Slurm script、sacct raw、
CSV、再生成scriptはreportの親directoryに保存。Job 367273、
source commit a959caa90a320c1327eab779f3da63eb8127a54c、
binary SHA-256 93424365c1e5df63ea2bfa68870041dfb163f6d7fd06c6c267faaad104be70a4。
Production solverは変更していない。</p>
</html>''')
    (out / 'report_ja.html').write_text(body)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    args = p.parse_args()
    rows = analyse(args.root, args.root / 'results')
    report(rows, args.root)
    print(args.root / 'report/report_ja.html')


if __name__ == '__main__':
    main()
