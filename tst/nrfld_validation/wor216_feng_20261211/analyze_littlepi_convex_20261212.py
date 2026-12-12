#!/usr/bin/env python3
"""Integrated convex coarse-plane comparison and standalone Japanese HTML."""
import base64
import csv
import html
import json
import re
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

import analyze_littlepi_speed_20261212 as speed

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
RAW = Path('/home/kosuke/simulation/wor216_littlepi_speed_20261212')


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def table(rows, columns, labels=None):
    labels = labels or columns
    body = ['<table><thead><tr>'] + [f'<th>{html.escape(x)}</th>' for x in labels] + ['</tr></thead><tbody>']
    for row in rows:
        body.append('<tr>')
        body.extend(f'<td>{html.escape(str(row.get(c, "")))}</td>' for c in columns)
        body.append('</tr>')
    return ''.join(body) + '</tbody></table>'


def main():
    ref128 = speed.reference.uniform_array(
        Path('/home/kosuke/simulation/wor216_highR_varcoeff10_20261212/uniform/n128'), 128)
    n32_saved = list(csv.DictReader((OUT / 'error_focus_comparison_20261212.csv').open()))
    n64_saved = list(csv.DictReader((OUT / 'error_focus_n64_comparison_20261212.csv').open()))
    acc = []
    names = {'current': 'Current', 'littlepi': 'LIF little-Pi',
             'cellavg': 'Cell-average Pi', 'convex': 'Convex coarse'}
    for n in (32, 64):
        for method in names:
            if method in ('littlepi', 'convex'):
                path = RAW / (f'{method}_n32_outer' if n == 32 else
                              ('littlepi_post0_mg2' if method == 'littlepi' else 'convex_n64_outer'))
                accuracy = speed.hdf_error(path, ref128)
                health = speed.log_health(path)
            else:
                if n == 32:
                    x = next(r for r in n32_saved if r['problem'] == 'variable opacity' and
                             r['placement'] == 'outer' and r['method'] ==
                             ('current' if method == 'current' else 'cellavg_pi'))
                    accuracy = dict(L1=float(x['L1_vs_N128']), L2=float(x['L2_vs_N128']),
                                    Linf=float(x['Linf_vs_N128']), min_Er=float(x['min_Er']))
                    health = dict(Newton=int(x['Newton']), FGMRES=int(x['FGMRES']),
                                  max_true_linear_residual=float(x['max_true_linear_residual']),
                                  Er_relative_drift=float(x['relative_Er_conservation']), retries=0)
                else:
                    x = next(r for r in n64_saved if r['placement'] == 'outer' and
                             r['method'] == ('current' if method == 'current' else 'cellavg_pi'))
                    accuracy = dict(L1=float(x['L1_vs_N128']), L2=float(x['L2_vs_N128']),
                                    Linf=float(x['Linf_vs_N128']), min_Er=float(x['min_Er']))
                    health = dict(Newton=int(x['Newton']), FGMRES=int(x['FGMRES']),
                                  max_true_linear_residual=float(x['max_true_linear_residual']),
                                  Er_relative_drift=float(x['Er_relative_drift']),
                                  retries=int(x['retries']))
            acc.append(dict(root_N=n, method=method, label=names[method], **accuracy, **health))
    write_csv('littlepi_convex_integrated_20261212.csv', acc)

    jv = []
    for method in ('centered', 'convex'):
        text = (RAW / f'jv_{method}' / 'mpi-0.log').read_text()
        pattern = (r'\[NRFLD global Jv\] direction=newton iteration=0 closure=frozen '
                   r'epsilon=([0-9.eE+-]+) region=coarse_fine_face cells=(\d+) '
                   r'l2_rel=([0-9.eE+-]+) tangent_l2_rel=([0-9.eE+-]+) '
                   r'ghost_l2_rel=([0-9.eE+-]+)')
        for eps, cells, rel, tangent, ghost in re.findall(pattern, text):
            jv.append(dict(method=method, epsilon=float(eps), cells=int(cells),
                           relative_mismatch=float(rel), tangent_relative_mismatch=float(tangent),
                           ghost_relative_difference=float(ghost)))
    write_csv('littlepi_convex_jv_20261212.csv', jv)

    perf = []
    for method in ('centered', 'convex'):
        for rep in (1, 2):
            path = RAW / 'convex_perf' / f'littlepi_positive_perf_{method}_rep{rep}_20261212'
            if not path.exists():
                continue
            assert (path / 'status.txt').read_text().strip() == 'returncode=0'
            data = [json.loads(p.read_text()) for p in path.glob('performance_rank*.json')]
            assert len(data) == 128
            critical = max(data, key=lambda d: d['wall_seconds'])
            perf.append(dict(method=method, replicate=rep, critical_rank=critical['rank'],
                             loop_step_wall_s=critical['wall_seconds'] / 10,
                             fld_solve_step_wall_s=critical['seconds']['fld_solve'] / 10,
                             **speed.log_health(path)))
    if perf:
        write_csv('littlepi_convex_perf_20261212.csv', perf)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10,
                         'legend.fontsize': 8, 'lines.linewidth': 1.6, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    colors = {'current': '#777777', 'littlepi': '#2774a8',
              'cellavg': '#d17a28', 'convex': '#a44766'}
    for method, label in names.items():
        mm = sorted((r for r in acc if r['method'] == method), key=lambda r: r['root_N'])
        axes[0].plot([r['root_N'] for r in mm], [r['L1'] for r in mm],
                     marker='o', color=colors[method], label=label)
    axes[0].set(xscale='log', yscale='log', xticks=[32, 64], xlabel='Root N (finest = 2N)',
                ylabel='Volume-weighted $E_r$ $L_1$ vs uniform N128')
    axes[0].set_xticklabels(['32', '64'])
    axes[0].set_xlim(30, 67)
    axes[0].xaxis.set_minor_locator(NullLocator())
    axes[0].grid(alpha=.2)
    axes[0].legend(frameon=False)
    mm = [r for r in acc if r['root_N'] == 64]
    axes[1].bar(range(4), [r['Newton'] for r in mm], color=[colors[r['method']] for r in mm])
    axes[1].set_xticks(range(4), [r['label'] for r in mm], rotation=18, ha='right')
    axes[1].set_ylabel('Newton iterations / 12 steps, root N64')
    axes[1].grid(axis='y', alpha=.2)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'figure_littlepi_convex_20261212.{ext}', dpi=180,
                    bbox_inches='tight')
    plt.close(fig)

    def embedded(name):
        b64 = base64.b64encode((OUT / name).read_bytes()).decode('ascii')
        return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(name)}">'

    view_acc = [dict(N=r['root_N'], method=r['label'], L1=f"{r['L1']:.6e}",
                     Newton=r['Newton'], FGMRES=r['FGMRES'],
                     drift=f"{r['Er_relative_drift']:.2e}") for r in acc]
    summary = list(csv.DictReader((OUT / 'littlepi_speed_summary_20261212.csv').open()))
    view_time = [dict(method=names.get(r['mode'].split('_')[0], r['mode']),
                      step=f"{float(r['loop_step_median_s']):.3f}" if r['loop_step_median_s'] else '—',
                      low=f"{float(r['loop_step_min_s']):.3f}" if r['loop_step_min_s'] else '—',
                      high=f"{float(r['loop_step_max_s']):.3f}" if r['loop_step_max_s'] else '—')
                 for r in summary[:3]]
    convex_time = ''
    if len(perf) == 4:
        z = {m: median(r['loop_step_wall_s'] for r in perf if r['method'] == m)
             for m in ('centered', 'convex')}
        convex_time = (f'<p>同一の新バイナリによる追加2回測定：中心勾配 little-Π 型 '
                       f'{z["centered"]:.3f} s/step、非負重み片側 {z["convex"]:.3f} s/step。'
                       f'差は {(z["convex"]/z["centered"]-1)*100:.1f}%（測定回数2）。</p>')
    acc_img = embedded('figure_littlepi_convex_20261212.png')
    time_img = embedded('figure_littlepi_speed_accuracy_20261212.png')
    doc = f'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>WOR-216 粗側線形補間の比較</title>
<style>body{{font-family:"Noto Sans CJK JP","Yu Gothic",sans-serif;max-width:1050px;margin:2rem auto;padding:0 1.5rem;line-height:1.65;color:#20242a}}h1,h2{{line-height:1.3}}img{{max-width:100%;height:auto;border:1px solid #ddd}}table{{border-collapse:collapse;margin:1rem 0 1.7rem;width:100%}}th,td{{border-bottom:1px solid #ccc;padding:.35rem .5rem;text-align:right}}th:first-child,td:first-child{{text-align:left}}code{{background:#f4f4f4;padding:.1rem .2rem}}.note{{background:#f2f6fa;padding:.7rem 1rem}}small{{color:#555}}</style>
<h1>WOR-216：粗側線形補間と計算時間</h1>
<p>2026-12-12。production solver、既定値、論文TeXは変更していない。以下は隔離branchの実験結果。</p>
<h2>結論</h2><p class="note">Feng の little-Π 型は<strong>二次収束する線形補間</strong>で、今回の FLD でも正常に収束した。ただし現行方式との精度差は小さく、主ループの短縮も確認できなかった。重みには負係数がある。別に作った<strong>全係数非負</strong>の片側線形法は、今回の格子では精度もNewton反復数も悪化した。現時点でproductionへの採用は勧めない。</p>
<h2>補間の違い</h2><p>2次元の正側subfaceで、Feng little-Π 型のghostは <code>G=-C₋/12+2C/3+C₊/12+F/3</code>。したがって負の重みがある。非負重み片側候補は <code>G=C/2+C₊/6+F/3</code>。3次元では <code>G=3C/8+Cy/8+Cz/8+Cyz/24+F/3</code>。両方とも一次関数を再現する。後者はFeng論文のstencilではない。</p>
<p>隣接するsubfaceの粗側値の平均を常に親粗セル値へ戻す条件と、固定された全係数非負の接線補間は一般には両立しない。平均で隣接セルの寄与をゼロにするには、非負の各寄与がゼロである必要がある。</p>
<h2>計算条件</h2><p>周期領域 (1,1.75,1.75)、外側x-slabに固定SMR 1段、root N=32/64、最細 N=64/128、8³ MeshBlock。輻射のみ、変動するflux limiterと10倍の滑らかなopacity変化。初期Er=1+0.5 cos[2π(x+y/1.75+z/1.75)]。dt=2.5×10⁻⁸を12step、t=3×10⁻⁷。Newton/FGMRES tolerance=10⁻¹⁰。N64はXD2000 4ノード128 MPI ranks。誤差の基準は保存済みuniform N128数値解で、厳密解ではない。</p>
<h2>精度と収束</h2>{acc_img}
{table(view_acc,['N','method','L1','Newton','FGMRES','drift'],['Root N','方式','Er L1','Newton / 12step','FGMRES / 12step','全Er相対変化'])}
<p>非負重み片側法はN64で現行方式よりL1が約53%大きく、Newtonは12→24回。すべての試験でErは正、FGMRES真残差は許容範囲内、retryなし。独立した2D一定係数Helmholtzでは片側法もほぼ二次収束したが、統合FLDの精度には界面線形作用素との整合が関係する。</p>
<h2>計算時間</h2>{time_img}
{table(view_time,['method','step','low','high'],['方式','主ループ中央値 [s/step]','最小','最大'])}
<p>3回の独立測定。各runで最初の2stepをwarm-upとして除外し、残り10stepについて128 rank中の最遅rankを採用した。HDF出力なし。ジョブ全体のwall timeにはMPI起動の大きな揺れがあり、図の左側は参考値。little-Π 型は現行より約3%長く、法線二次候補より約7%短い一方、L1は後者の2.86倍。</p>{convex_time}
<h2>線形作用素の診断</h2><p>非負重み片側法のN32一歩試験で、固定closure・epsilon=10⁻⁵の粗細界面Jv有限差分相対不一致は6.38×10⁻⁶。中心勾配 little-Π 型は1.07×10⁻⁷。現行の線形作用素との整合性低下が、追加Newton反復に関係する可能性がある。</p>
<h2>保存先・再現性</h2><p>隔離branch <code>codex/wor216-littlepi-speed-20261212</code>、実験commit <code>0e154b765bdd507010c1ee10c9f4b3c007402202</code>（後続の報告commitあり）。旧共通binary SHA-256 <code>71df15ccd5c2c5a0e3bac78ee8968fdd14a01e5450f8411383bc3433a38dfb22</code>、非負候補binary SHA-256 <code>394c51aa50df6c4ebe770073a97f6de9574294b28bed6be92f2c33de8c807205</code>。入力のSHAは各raw runの <code>hashes.txt</code> に保存。Slurm: 363117/119/122/123/127、非負候補 363237/238/245/246。raw HDF/log/入力/環境は <code>/home/kosuke/simulation/wor216_littlepi_speed_20261212</code>、CSV/作図scriptと軽量のrun記録は同じGitHub branchの <code>tst/nrfld_validation/wor216_feng_20261211</code>。</p>
<p><small>参考：<a href="https://doi.org/10.1016/j.jcp.2017.09.065">Feng et al. (2018)</a> は、少なくとも線形のghost補間とFASの質量保存補正を組み合わせた場合に、いくつかの試験で漸近的な二次収束を報告する。ここでの非負重み片側法の結論を原論文に帰属させない。</small></p>
</html>'''
    (OUT / 'littlepi_speed_report_ja_20261212.html').write_text(doc)
    print('wrote', OUT / 'littlepi_speed_report_ja_20261212.html')


if __name__ == '__main__':
    main()
