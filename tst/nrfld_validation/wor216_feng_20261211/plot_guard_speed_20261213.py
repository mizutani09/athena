#!/usr/bin/env python3
"""Make a compact, reproducible summary of guard accuracy and speed trials."""
import base64
import csv
import html
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent/'results'

def load(name):
    return list(csv.DictReader((root/name).open()))

def valid(rows, **filters):
    return [r for r in rows if r.get('returncode')=='0'
            and all(r.get(k)==v for k,v in filters.items())]

screen=load('guard_speed_screen_20261213.csv')
grid=load('guard_grid_tradeoff_20261213.csv')
profile=load('guard_fgmres_profile_20261213.csv')
stress=load('guard_speed_stress_20261213.csv')
dedicated=load('guard_mdebug_mg_20261213.csv') if (root/'guard_mdebug_mg_20261213.csv').exists() else []
hcache=load('guard_mdebug_hcache_20261213.csv') if (root/'guard_mdebug_hcache_20261213.csv').exists() else []

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.labelsize':11,'axes.titlesize':11,
                     'legend.fontsize':9,'lines.linewidth':1.8,
                     'savefig.bbox':'tight'})
fig,axs=plt.subplots(1,3,figsize=(12.2,3.9))
names={'uniform64':'Uniform 64³','smr64':'Guarded SMR 64→128',
       'uniform128':'Uniform 128³'}
colors={'uniform64':'#4477aa','smr64':'#228833','uniform128':'#cc6677'}
for mode in ('uniform64','smr64','uniform128'):
    rr=valid(grid,grid=mode)
    if not rr: continue
    x=np.array([float(r['max_rank_compute_step']) for r in rr])
    y=max(float(rr[0]['L1']),1e-17)  # display reference at the axis floor
    axs[0].scatter(x,np.full_like(x,y),color=colors[mode],s=36,
                   label=names[mode],alpha=.7)
    axs[0].scatter([np.median(x)],[y],marker='|',s=220,
                   color=colors[mode],linewidths=2.0)
axs[0].set_yscale('log')
axs[0].set_xlabel('Max-rank compute time / step [s]')
axs[0].set_ylabel('Volume-weighted L1 vs uniform 128³')
axs[0].set_title('(a) Localized Gaussian; same 64 ranks')
axs[0].set_ylim(5e-18,1e-5)
axs[0].text(.98,.04,'Uniform 128³ is the reference (L1 = 0)',
            transform=axs[0].transAxes,ha='right',va='bottom',fontsize=8)
axs[0].legend(loc='best')
axs[0].grid(alpha=.25)

groups=[('opt_control','Control binary'),('cache','Guard cache'),
        ('face','Face trial (inactive)'),('both','Both flags')]
for idx,(mode,label) in enumerate(groups):
    a={r['repeat']:r for r in valid(screen,kind='screen',mode=mode)}
    b={r['repeat']:r for r in valid(screen,kind='screen',mode='opt_control')}
    vals=[float(a[k]['max_rank_compute_step'])/
          float(b[k]['max_rank_compute_step']) for k in sorted(a.keys()&b.keys())]
    axs[1].scatter(vals,[idx]*len(vals),color='#4477aa',s=34)
    axs[1].scatter([statistics.median(vals)],[idx],color='#cc3311',marker='|',s=250)
axs[1].axvline(1,color='k',linestyle='--',linewidth=1)
axs[1].set_yticks(range(len(groups)),[g[1] for g in groups])
axs[1].set_xlabel('Time / matching control (same binary)')
axs[1].set_title('(b) Code trials, smooth cube')
axs[1].grid(axis='x',alpha=.25)

for idx,r in enumerate(profile):
    parts=[float(r[k]) for k in ('preconditioner_median','apply_median',
                                'reductions_median','unattributed_median')]
    bottom=0
    for value,color,label in zip(parts,['#228833','#4477aa','#eeaa33','#999999'],
                                 ['MG preconditioner','Schur apply','Reductions','Other']):
        axs[2].bar(idx,value,bottom=bottom,color=color,width=.55,
                   label=label if idx==0 else None)
        bottom+=value
axs[2].set_xticks([0,1],['Smooth cube','Gaussian'])
axs[2].set_ylabel('FGMRES time per rank [s]')
axs[2].set_title('(c) Instrumented FGMRES')
axs[2].legend(loc='upper left')
axs[2].grid(axis='y',alpha=.25)
fig.tight_layout()
pdf=root/'guard_speed_summary_20261213.pdf'
png=root/'guard_speed_summary_20261213.png'
fig.savefig(pdf)
fig.savefig(png,dpi=170)
plt.close(fig)

def row_table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+\
        '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+
        '</tr>' for row in rows)+'</tbody></table>'

gridrows=[]
for mode in ('uniform64','smr64','uniform128'):
    rr=valid(grid,grid=mode)
    if rr:
        gridrows.append((names[mode],rr[0]['active_cells'],
                         f"{float(rr[0]['L1']):.4g}",
                         f"{statistics.median(float(r['max_rank_compute_step']) for r in rr):.4f}",
                         ', '.join(r['fgmres_iterations'] for r in rr)))
mgrows=[]
for mode in ('h0_mg22','h0_mg11','h1_mg22','h1_mg11','mg22','mg11'):
    kind='mg_smooth' if mode.startswith('mg') else 'mg'
    rr=valid(screen,kind=kind,mode=mode)
    if rr:
        mgrows.append((kind,mode,len(rr),
                       f"{statistics.median(float(r['max_rank_compute_step']) for r in rr):.4f}",
                       ', '.join(sorted(set(r['fgmres_iterations'] for r in rr)))))
im='data:image/png;base64,'+base64.b64encode(png.read_bytes()).decode()
dedicated_html=''
if dedicated:
    fig2,ax=plt.subplots(figsize=(6.2,3.6))
    dedicated_rows=[]
    for j,problem in enumerate(('cube10','sharp_cube10')):
        baseline={int(r['repeat']):r for r in valid(dedicated,problem=problem,mode='mg22')}
        trial={int(r['repeat']):r for r in valid(dedicated,problem=problem,mode='mg11')}
        reps=sorted(baseline.keys()&trial.keys())
        ratios=[float(trial[i]['max_rank_compute_step'])/
                float(baseline[i]['max_rank_compute_step']) for i in reps]
        if not ratios: continue
        ax.plot(reps,ratios,'o-',label='Smooth cube' if j==0 else 'Gaussian')
        dedicated_rows.append((problem,len(reps),f'{statistics.median(ratios):.4f}',
            ', '.join(str(trial[i]['fgmres_iterations']) for i in reps),
            ', '.join(str(baseline[i]['fgmres_iterations']) for i in reps)))
    ax.axhline(1,color='k',linestyle='--',linewidth=1)
    ax.set_xlabel('Independent paired run')
    ax.set_ylabel('Compute time ratio: MG 1/1 ÷ MG 2/2')
    ax.set_xticks([1,2,3,4,5])
    ax.legend()
    ax.grid(alpha=.25)
    fig2.tight_layout()
    dpng=root/'guard_mdebug_mg_20261213.png'
    fig2.savefig(dpng,dpi=170)
    fig2.savefig(root/'guard_mdebug_mg_20261213.pdf')
    plt.close(fig2)
    dim='data:image/png;base64,'+base64.b64encode(dpng.read_bytes()).decode()
    dedicated_html='<h2>M-debug paired MG comparison</h2><img alt="MG paired timing" src="'+dim+'">'+\
        row_table(['Problem','Paired runs','Median 1/1 ÷ 2/2',
                   'FGMRES 1/1','FGMRES 2/2'],dedicated_rows)+\
        '<p>Same binary, 112 MPI ranks on M-debug; no other job was observed on the node at status checks. The scheduler ignored --exclusive for this one-node allocation, so this is not a guaranteed dedicated-node measurement.</p>'
if hcache:
    off={int(r['repeat']):r for r in valid(hcache,mode='cache_off')}
    on={int(r['repeat']):r for r in valid(hcache,mode='cache_on')}
    reps=sorted(off.keys()&on.keys())
    if reps:
        ratios=[float(on[i]['max_rank_compute_step'])/
                float(off[i]['max_rank_compute_step']) for i in reps]
        dedicated_html+='<h3>Coefficient-hierarchy cache with MG 1/1, Gaussian</h3>'+\
            row_table(['Paired runs','Median cache-on ÷ cache-off','Paired ratios'],
                      [(len(reps),f'{statistics.median(ratios):.4f}',
                        ', '.join(f'{x:.4f}' for x in ratios))])
body='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>WOR-216 guarded SMR: accuracy and speed</title>
<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1200px;margin:2em auto;padding:0 1em;color:#222}
img{max-width:100%}table{border-collapse:collapse;margin:1em 0}td,th{padding:.35em .7em;border:1px solid #bbb}
th{background:#eee}code{background:#f4f4f4;padding:.1em .2em}</style>
<h1>WOR-216 正値ガード付きSMR：精度と計算時間</h1>
<p>固定publication solverは変更していない。ここでの変更は独立した実験worktreeに限定する。
L1は有限解像度のuniform 128³数値解との差であり、厳密解に対する誤差ではない。</p>
<img alt="Accuracy and speed plots" src="'''+im+'''">
<h2>同一格子問題の比較</h2>'''+row_table(
    ['格子','active cells','L1 vs uniform 128³','compute s/step median','FGMRES total'],gridrows)+'''
<p>同じ物理設定と固定dtで12 step、最初の2 stepを除く10 stepを測定。1 shared XD node、64 MPI ranks。
初期化とHDF出力時間を除いた最大rankの計算時間を示す。探索的な共有ノード測定であり、専有ノードの性能値ではない。</p>
'''+dedicated_html+'''
<h2>MG設定の探索</h2>'''+row_table(
    ['問題','条件','有効run','compute s/step median','FGMRES total'],mgrows)+'''
<p>h0/h1はMG coefficient hierarchy cacheの無効/有効、mg22とmg11はpre/post smoothing回数。
mg33の1 runはcycle 0で4分以上進行しなかったため中断し、速度評価に含めない。</p>
<h2>読み取り</h2>
<ul><li>局在したGaussianでは、SMRが粗いuniformより小さい数値差を少ないcellで得られる。</li>
<li>滑らかな全域cosineではSMRの精度上の利益は確認できず、粗格子領域の誤差が支配する。</li>
<li>FGMRES計測ではMG前処理、Schur operator、reductionの順に時間を使う。計測器のoverheadを含む。</li>
<li>guard cache候補は同一binaryの対照より速くならなかった。face trialは今回の演算分岐で無効であり、速度結果から採否は判断できない。</li>
<li>新しいdefaultやproduction solverへの統合を、この探索結果だけで決めない。</li></ul>
<h2>Provenance</h2><p>出版用固定source 54494e9ee31c8abf87e2a7b9429748516383dd5d、
src tree 62db17d416cd7f2e733b134d95f939a7c33746cf。
実験guard source cbe2bb3bd59b38fb507e9826b74b58d5420aa72b。
raw input、environment、hashes、logs、performance JSONは
<code>/home/kosuke/simulation/wor216_guard_speed_20261213</code> に保存。
各CSVと再生成scriptは本ディレクトリにある。</p></html>'''
(root/'guard_speed_summary_ja_20261213.html').write_text(body)
print(pdf,png,root/'guard_speed_summary_ja_20261213.html')
