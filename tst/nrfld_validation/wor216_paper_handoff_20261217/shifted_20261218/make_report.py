#!/usr/bin/env python3
"""Render matched time and accuracy comparisons from validated run CSV."""
from __future__ import annotations
import argparse
import base64
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

POSITION_LABEL = {
    'center': 'Center (0.5, 0.5, 0.5)',
    'face': 'Face (0.25, 0.5, 0.5)',
    'coarse': 'Coarse region (0.125, 0.5, 0.5)',
    'diagonal': 'Diagonal (0.375, 0.625, 0.375)',
    'corner': 'Corner (0.25, 0.25, 0.25)',
}
CASES = ('u32', 'u40', 's32', 'u64', 'u80', 's64', 'u128')
def label(case):
    return {'s32': 'S32/64', 's64': 'S64/128'}.get(case, case.upper())

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
    'font.size': 9, 'axes.labelsize': 10, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.linewidth': 0.8, 'lines.linewidth': 1.4, 'pdf.fonttype': 42})

def read_rows(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key in ('L1', 'L2', 'Linf', 'wall_seconds', 'energy_relative_drift',
                    'max_true_linear_relative_residual', 'initial_Linf', 'min_Er'):
            r[key] = float(r[key])
        for key in ('active_cells', 'fgmres_iterations', 'newton_iterations', 'repeat'):
            r[key] = int(r[key])
    return rows

def summarize(rows):
    assert len({r['binary_sha'] for r in rows}) == 1
    groups = defaultdict(list)
    for row in rows:
        groups[(row['position'], row['case'])].append(row)
    summaries = []
    for position in POSITION_LABEL:
        for case in CASES:
            rr = groups[(position, case)]
            if len(rr) != 3:
                raise RuntimeError(f'{position} {case}: expected 3 valid repeats, got {len(rr)}')
            assert len({r['binary_sha'] for r in rr}) == 1
            assert len({r['active_cells'] for r in rr}) == 1
            item = {'position': position, 'case': case,
                    'active_cells': rr[0]['active_cells'],
                    'L1_median': median(r['L1'] for r in rr),
                    'L1_min': min(r['L1'] for r in rr), 'L1_max': max(r['L1'] for r in rr),
                    'wall_median_s': median(r['wall_seconds'] for r in rr),
                    'wall_min_s': min(r['wall_seconds'] for r in rr),
                    'wall_max_s': max(r['wall_seconds'] for r in rr),
                    'fgmres_median': median(r['fgmres_iterations'] for r in rr),
                    'newton_median': median(r['newton_iterations'] for r in rr),
                    'max_energy_drift': max(abs(r['energy_relative_drift']) for r in rr),
                    'max_true_residual': max(r['max_true_linear_relative_residual'] for r in rr),
                    'min_Er': min(r['min_Er'] for r in rr),
                    'max_initial_Linf': max(r['initial_Linf'] for r in rr)}
            summaries.append(item)
    for position in POSITION_LABEL:
        bycase = {r['case']: r for r in summaries if r['position'] == position}
        for case, counterpart in (('s32','u40'),('s64','u80')):
            item = bycase[case]
            control = bycase[counterpart]
            item['L1_ratio_vs_near_equal_work'] = item['L1_median']/control['L1_median']
            item['wall_ratio_vs_near_equal_work'] = item['wall_median_s']/control['wall_median_s']
    return summaries

def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf', bbox_inches='tight', pad_inches=0.12)
    fig.savefig(out / f'{name}.png', dpi=210, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)

def plot_setup(out):
    x = np.linspace(0, 1, 401)
    y = np.linspace(0, 1, 401)
    xx, yy = np.meshgrid(x, y)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.5), layout='constrained')
    for ax, (position, center) in zip(axes.flat, (
            ('center',(0.5,0.5,0.5)), ('face',(0.25,0.5,0.5)),
            ('coarse',(0.125,0.5,0.5)), ('diagonal',(0.375,0.625,0.375)),
            ('corner',(0.25,0.25,0.25)))):
        dx = ((xx-center[0]+0.5) % 1)-0.5
        dy = ((yy-center[1]+0.5) % 1)-0.5
        # z is held at each pulse center in this initial-condition slice.
        value = np.exp(-(dx*dx+dy*dy)/(2*0.06**2))
        ax.imshow(value, extent=(0,1,0,1), origin='lower', vmin=0, vmax=1,
                  cmap='magma', interpolation='nearest')
        ax.add_patch(plt.Rectangle((0.25,0.25),0.5,0.5,fill=False,
                                   edgecolor='cyan', linewidth=1.2))
        ax.plot(center[0], center[1], 'o', color='white', markersize=3)
        ax.set(title=POSITION_LABEL[position], xlabel='x', ylabel='y',
               xlim=(0,1), ylim=(0,1), aspect='equal')
    axes.flat[-1].axis('off')
    axes.flat[-1].text(0.04,0.85,'White/cyan: refined cube boundary\n'
        'Slice at z = Gaussian center\n'
        r'$D(x)/D_0=1+0.5\cos(2\pi x)$\n'
        r'$\sigma=0.06$, $E_0=1$, $A=0.05$',va='top')
    save(fig, out, 'setup_positions')

def plot_time(summary, out):
    fig, axes = plt.subplots(2,3,figsize=(10.5,6.2),layout='constrained')
    for ax, position in zip(axes.flat, POSITION_LABEL):
        rr = {r['case']:r for r in summary if r['position']==position}
        yy=np.arange(len(CASES))
        med=np.array([rr[c]['wall_median_s'] for c in CASES])
        low=np.array([rr[c]['wall_min_s'] for c in CASES])
        high=np.array([rr[c]['wall_max_s'] for c in CASES])
        colors=['#b45f13' if c.startswith('s') else '#165a9e' for c in CASES]
        ax.barh(yy,med,xerr=np.vstack((med-low,high-med)),color=colors,
                edgecolor='#333',height=0.66,capsize=2,error_kw={'linewidth':0.8})
        ax.set(yticks=yy,yticklabels=[label(c) for c in CASES],
               xlabel='Total wall time for 12 steps (s)',title=POSITION_LABEL[position])
        ax.invert_yaxis(); ax.grid(axis='x',alpha=0.2)
        ax.set_axisbelow(True)
    axes.flat[-1].axis('off')
    axes.flat[-1].text(0.04,0.85,'Bars: median of 3 independent runs\n'
        'Whiskers: observed min–max\n'
        'Blue: uniform; orange: fixed SMR\n'
        '64 MPI ranks; one reserved P node\n'
        'Includes initialization and output I/O',va='top')
    save(fig,out,'wall_time_by_position')

def plot_accuracy(summary,out):
    fig,axes=plt.subplots(2,3,figsize=(10.5,6.2),layout='constrained')
    for ax,position in zip(axes.flat,POSITION_LABEL):
        rr={r['case']:r for r in summary if r['position']==position}
        for cases,color,marker,name in ((('u32','u40','u64','u80','u128'),'#165a9e','o','Uniform'),
                                        (('s32','s64'),'#b45f13','D','Fixed SMR')):
            xx=[rr[c]['active_cells'] for c in cases]
            yy=[rr[c]['L1_median'] for c in cases]
            ax.plot(xx,yy,color=color,marker=marker,label=name,markerfacecolor='white' if name=='Uniform' else color)
            for c,x,y in zip(cases,xx,yy):
                if c in ('u40','u80','s32','s64'):
                    ax.annotate(label(c),(x,y),xytext=(3,3),textcoords='offset points',fontsize=6)
        ax.set(xscale='log',yscale='log',xlabel='Active cells',ylabel=r'Volume-weighted $L_1$ error',
               title=POSITION_LABEL[position]); ax.grid(True,which='both',alpha=0.2)
    handles,legend_labels=axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(handles,legend_labels,loc='upper left',frameon=False,fontsize=8)
    axes.flat[-1].text(0.04,0.68,'Reference: converged Fourier–Galerkin\n'
        'backward-Euler cell averages\n'
        'Markers: median of 3 physical repeats\n'
        'SMR 32/64: root 32, finest 64\n'
        'SMR 64/128: root 64, finest 128',va='top')
    save(fig,out,'accuracy_by_position')

def plot_accuracy_vs_wall(summary,out):
    fig,axes=plt.subplots(2,3,figsize=(10.5,6.2),layout='constrained')
    for ax,position in zip(axes.flat,POSITION_LABEL):
        rr={r['case']:r for r in summary if r['position']==position}
        for cases,color,marker,name in ((('u32','u40','u64','u80','u128'),'#165a9e','o','Uniform'),
                                        (('s32','s64'),'#b45f13','D','Fixed SMR')):
            for case in cases:
                r=rr[case]
                x=r['wall_median_s']; y=r['L1_median']
                ax.errorbar(x,y,xerr=[[x-r['wall_min_s']],[r['wall_max_s']-x]],
                            fmt=marker,color=color,markerfacecolor='white' if name=='Uniform' else color,
                            markersize=5,capsize=2,linewidth=0.8)
                if case in ('u40','u80','s32','s64'):
                    ax.annotate(label(case),(x,y),xytext=(3,3),textcoords='offset points',fontsize=6)
        ax.set(yscale='log',xlabel='Total wall time for 12 steps (s)',
               ylabel=r'Volume-weighted $L_1$ error',title=POSITION_LABEL[position])
        ax.grid(True,which='both',alpha=0.2)
    axes.flat[-1].axis('off')
    axes.flat[-1].text(0.04,0.85,'Lower left: less time and less error\n'
        'Horizontal range: observed min–max\n'
        '64 MPI ranks, node CPUs fully reserved\n'
        'Total wall includes startup and I/O',va='top')
    save(fig,out,'accuracy_vs_wall')

def embedded(out,name):
    encoded=base64.b64encode((out/f'{name}.png').read_bytes()).decode('ascii')
    return f'<a href="{name}.pdf"><img src="data:image/png;base64,{encoded}" alt="{name}"></a>'

def html_report(summary,out):
    trs=[]
    for r in summary:
        ratio=r.get('L1_ratio_vs_near_equal_work')
        wratio=r.get('wall_ratio_vs_near_equal_work')
        trs.append('<tr><td>%s</td><td>%s</td><td>%d</td><td>%.3g</td><td>%.2f [%.2f, %.2f]</td><td>%s</td><td>%s</td><td>%.0f</td></tr>' % (
            r['position'],label(r['case']),r['active_cells'],r['L1_median'],
            r['wall_median_s'],r['wall_min_s'],r['wall_max_s'],
            '—' if ratio is None else f'{ratio:.3f}',
            '—' if wratio is None else f'{wratio:.3f}',r['fgmres_median']))
    best=[]
    for position in POSITION_LABEL:
        by={r['case']:r for r in summary if r['position']==position}
        best.append(f'<li><b>{position}</b>: S32/64 vs U40: L1 ratio '
                    f'{by["s32"]["L1_ratio_vs_near_equal_work"]:.3f}, wall ratio '
                    f'{by["s32"]["wall_ratio_vs_near_equal_work"]:.3f}; '
                    f'S64/128 vs U80: L1 ratio '
                    f'{by["s64"]["L1_ratio_vs_near_equal_work"]:.3f}, wall ratio '
                    f'{by["s64"]["wall_ratio_vs_near_equal_work"]:.3f}.</li>')
    center32=next(r for r in summary if r['position']=='center' and r['case']=='s32')
    center64=next(r for r in summary if r['position']=='center' and r['case']=='s64')
    shifted=[r for r in summary if r['position']!='center' and r['case'] in ('s32','s64')]
    shifted_error_range=(min(r['L1_ratio_vs_near_equal_work'] for r in shifted),
                         max(r['L1_ratio_vs_near_equal_work'] for r in shifted))
    max_initial=max(r['max_initial_Linf'] for r in summary)
    max_drift=max(r['max_energy_drift'] for r in summary)
    max_residual=max(r['max_true_residual'] for r in summary)
    min_er=min(r['min_Er'] for r in summary)
    position_rows=[]
    for position, center in (('center',(0.5,0.5,0.5)),('face',(0.25,0.5,0.5)),
                             ('coarse',(0.125,0.5,0.5)),('diagonal',(0.375,0.625,0.375)),
                             ('corner',(0.25,0.25,0.25))):
        relative_d=1+0.5*np.cos(2*np.pi*center[0])
        tau=0.06**2/(0.06245676208333333*relative_d)
        position_rows.append(f'<tr><td>{position}</td><td>{center}</td>'
                             f'<td>{relative_d:.3f}</td><td>{tau:.4f}</td>'
                             f'<td>{0.003/tau:.3f}</td></tr>')
    html=f'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>WOR-216 Gaussian位置と実行時間</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1180px;margin:2em auto;line-height:1.6;color:#20232a}}
img{{width:100%;height:auto;border:1px solid #ddd}}table{{border-collapse:collapse;font-size:0.88em;width:100%}}
th,td{{border-bottom:1px solid #ddd;padding:.35em .5em;text-align:right}}th:first-child,td:first-child{{text-align:left}}
section{{margin:2em 0}}code{{background:#eee;padding:1px 3px}}</style>
<h1>WOR-216：Gaussian位置とSMRの精度・実行時間</h1>
<p>2026-12-18。<b>全5位置×7格子×3独立run</b>を同一の検証用binary、64 MPI ranksで比較した。ここでS32/64はroot 32³・finest 64³、S64/128はroot 64³・finest 128³を表す。</p>
<section><h2>最初に読む結論</h2><p>Gaussianを細分化領域の中央に置いた場合、ほぼ同数の有効セルを持つuniform対照に対し、SMRのL1誤差比はS32/64で{center32['L1_ratio_vs_near_equal_work']:.3f}、S64/128で{center64['L1_ratio_vs_near_equal_work']:.3f}と小さい。一方、総実行時間比はそれぞれ{center32['wall_ratio_vs_near_equal_work']:.3f}、{center64['wall_ratio_vs_near_equal_work']:.3f}で、今回の短い計算ではSMRの時間短縮は見られない。</p><p>山を面・粗領域・斜め位置・角へ移すと、同じ近似計算量のuniform対照に対するSMRのL1誤差比は{shifted_error_range[0]:.3f}–{shifted_error_range[1]:.3f}となり、今回選んだ位置ではuniformより大きい。中心をどこに置くか、細分化領域が山とその裾をどれだけ覆うかが結果を左右する。面・角の試験だけから界面離散化を単独原因と断定しない。</p></section>
<section><h2>計算設定</h2><p>周期箱 [0,1]³、中央の[0.25,0.75]³を一段だけ固定細分化。初期値は E<sub>r</sub>=1+0.05 exp[-|x−x<sub>c</sub>|²/(2×0.06²)] の周期像の和を厳密にセル平均したもの。<b>Gaussianの中心</b>を図内に示す。D(x)=D₀[1+0.5 cos(2πx)]、D₀=0.06245676208333333、固定flux limiter λ=1/3。Hydro更新は通常通り実行し、初期速度は0、gas pressureは一様。FLDのmatter–radiation exchangeとradiation forceはoff。dt=0.00025、12 step、t=0.003。Newton/FGMRESの閾値はいずれも1e−10。</p>{embedded(out,'setup_positions')}
<p>参考として局所拡散時間を τ<sub>diff</sub>=σ²/D(x<sub>c</sub>) と定義する。係数が空間変化するのでこれは厳密な全体緩和時間ではなく、初期山の位置による拡散の速さを示す目安である。</p><table><thead><tr><th>位置</th><th>Gaussian中心</th><th>D(xc)/D0</th><th>τdiff</th><th>t/τdiff</th></tr></thead><tbody>{''.join(position_rows)}</tbody></table></section>
<section><h2>計算時間</h2><p>棒は3回のwall time中央値、ひげは実測最小–最大。12 stepの総時間で、初期化とHDF出力も含む。XDのP-test-aで1ノードの224論理CPUをすべて確保し、実際は64 MPI ranksを起動した。位置ごとに7格子を交互順序で3回実行し、自己ジョブの重複を避けた。別位置同士は別allocationなので厳密な速度比は同位置内で読む。</p>{embedded(out,'wall_time_by_position')}</section>
<section><h2>解析参照解に対する誤差</h2><p>D(x)が位置依存のため単純なGaussian閉形式解は使わない。周期GaussianのFourier係数に中心位置の位相を入れ、Backward Eulerの各stepで三重対角のFourier–Galerkin系を解いた。K=32と40の差を確認し、各セルの参照解はFourier modeを厳密に体積平均して比較した。L1は全計算領域の体積重み付き絶対誤差。</p>{embedded(out,'accuracy_by_position')}</section>
<section><h2>時間と誤差を同時に見る</h2><p>左下ほど、同じ12 stepを短時間で計算して誤差も小さい。水平線は3回のwall time実測範囲。短い計算ではMPI起動とI/Oの割合が大きいため、この図は長時間のproduction計算にそのまま外挿しない。</p>{embedded(out,'accuracy_vs_wall')}</section>
<section><h2>数値一覧</h2><p>L1比と時間比は、それぞれほぼ同数のactive cellを持つU40またはU80に対するSMRの値。1未満ならSMRが小さい。時間には初期化/I/Oを含むので、純粋なsolver kernel速度とは解釈しない。</p>
<table><thead><tr><th>中心位置</th><th>格子</th><th>Active cells</th><th>L1</th><th>Wall s: median [range]</th><th>L1比</th><th>時間比</th><th>FGMRES総数</th></tr></thead><tbody>{''.join(trs)}</tbody></table></section>
<section><h2>近い計算量での比較</h2><ul>{''.join(best)}</ul></section>
<section><h2>健全性と範囲</h2><p>105/105 runで12/12 stepのNewton収束を確認。最大の初期cell-average差は{max_initial:.3e}、相対輻射エネルギーdriftは最大{max_drift:.3e}、報告された真の線形相対残差は最大{max_residual:.3e}、最小E<sub>r</sub>は{min_er:.15g}。失敗runや恣意的な除外はない。MPI launchの最大RSSはrankごとのpeak RSSと同一ではないため、ここでは時間と誤差を主指標とした。これは固定limiter λを用いる線形diffusion検証であり、非線形FLDやproduction solverの性能を直接代表しない。全runの入力、binary hash、logs、HDF、CSVは同じ出力rootに保存した。production solverと論文TeXは変更していない。</p></section>
<section><h2>再現性</h2><p>検証用source commit <code>a959caa90a320c1327eab779f3da63eb8127a54c</code>、src tree <code>83c3af602368e874e6797fcf3e30976648e8f817</code>、XD binary SHA-256 <code>93424365c1e5df63ea2bfa68870041dfb163f6d7fd06c6c267faaad104be70a4</code>。固定publication solver由来のNRFLDコードは変更していない。Slurm job 366972–366976、各位置を1 jobとして順次実行。pilotは366968。</p><p><code>python3 analyze_shifted.py ROOT --out results/run_metrics.csv</code>、<code>python3 make_report.py results/run_metrics.csv --out report</code>。CSV: <a href="../results/run_metrics.csv">全run</a>、<a href="../results/summary.csv">要約</a>。</p></section>
</html>'''
    (out/'report_ja.html').write_text(html)

def main():
    p=argparse.ArgumentParser();p.add_argument('csv',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=read_rows(a.csv);summary=summarize(rows)
    summary_path=a.csv.parent/'summary.csv'
    with summary_path.open('w',newline='') as f:
        fieldnames=list(dict.fromkeys(key for row in summary for key in row))
        writer=csv.DictWriter(f,fieldnames=fieldnames,lineterminator='\n')
        writer.writeheader();writer.writerows(summary)
    plot_setup(a.out);plot_time(summary,a.out);plot_accuracy(summary,a.out)
    plot_accuracy_vs_wall(summary,a.out);html_report(summary,a.out)
    print(f'wrote {a.out}/report_ja.html')

if __name__=='__main__': main()
