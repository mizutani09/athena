#!/usr/bin/env python3
"""Regenerate the first independent Feng-comparison figures and HTML."""
from __future__ import annotations

import csv
import base64
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.labelsize':10,'axes.titlesize':10,
                     'legend.fontsize':8,'lines.linewidth':1.6,
                     'lines.markersize':5,'pdf.fonttype':42})


def load(name:str)->list[dict]:
    with (OUT/name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def save(fig,name:str):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)


def main():
    # Original schematic from the tested coordinates and exact rational
    # weights; the paper's copyrighted Figure 4 is not copied here.
    layouts=[
      ('LIF Δ',{'C':(-1,0,'2/3'),'Fu':(.5,.5,'2/3'),
                  'Fl':(.5,-.5,'−1/3')}),
      ('LIF little-Π',{'Cm':(-1,-2,'−1/12'),'C':(-1,0,'2/3'),
                       'Cp':(-1,2,'1/12'),'F0':(.5,.5,'1/3')}),
      ('QIF Λ',{'C':(-1,0,'8/15'),'F1':(.5,1.5,'2/3'),
                 'F2':(1.5,2.5,'−1/5')}),
      ('QIF Π',{'Cm':(-1,-2,'−1/20'),'C':(-1,0,'1/2'),
                 'Cp':(-1,2,'1/12'),'F0':(.5,.5,'2/3'),
                 'F1':(1.5,.5,'−1/5')})]
    fig,axs=plt.subplots(2,2,figsize=(8.4,7.1))
    for ax,(title,nodes) in zip(axs.flat,layouts):
        ax.axvline(0,color='0.4',linestyle='--',linewidth=1)
        ax.scatter([-.5],[.5],marker='*',s=110,color='C3',zorder=5)
        ax.annotate('G',(-.5,.5),xytext=(-.35,.55),fontsize=9)
        for name,(x,y,weight) in nodes.items():
            ax.scatter([x],[y],color='C0' if x<0 else 'C1',s=35,zorder=5)
            ax.annotate(f'{name}: {weight}',(x,y),xytext=(5,4),
                        textcoords='offset points',fontsize=8)
        ax.set(xlim=(-1.45,2.7),ylim=(-2.45,3.15),
               xlabel='normal coordinate / fine h',
               ylabel='tangential coordinate / fine h',title=title)
        ax.grid(alpha=.15)
    fig.suptitle('Ghost G at (−1/2, +1/2): Figure 4 stencil geometry')
    fig.tight_layout(rect=(0,0,1,.96),h_pad=1.4)
    save(fig,'figure_stencil_geometry')

    tab=load('table1_reproduction.csv')
    fig,ax=plt.subplots(figsize=(5.7,3.6))
    for method,color,mark in [('LIF','C0','o'),('QIF','C1','s'),
                              ('CI','C3','^')]:
        data=sorted((r for r in tab if r['method']==method),
                    key=lambda r:int(r['root_n']))
        n=np.array([int(r['root_n']) for r in data])
        ax.loglog(n,[float(r['Linf']) for r in data],color=color,
                  marker=mark,label=method+' independent')
        ax.loglog(n,[float(r['paper_Linf']) for r in data],color=color,
                  linestyle='none',marker=mark,fillstyle='none',
                  label=method+' Feng Table 1')
    ax.set(xlabel='Root-grid cells N',ylabel=r'$L_\infty$ error',
           title='1D Helmholtz, Feng Table 1')
    ax.grid(True,which='both',alpha=.25)
    ax.legend(ncol=2)
    save(fig,'figure_1d_table1')

    rows=load('helmholtz_2d_slab.csv')
    fig,axs=plt.subplots(1,2,figsize=(10.5,3.8),sharey=True)
    methods=['Uniform_N64','Uniform_N128','LIF_Delta','LIF_littlePi',
             'QIF_Lambda','QIF_Pi','QIF_Pi_cellavg_adapted',
             'QI_Lambda_nonconservative']
    labels={'LIF_Delta':'LIF Δ / current 2D',
            'LIF_littlePi':'LIF little-Π',
            'QIF_Lambda':'QIF Λ', 'QIF_Pi':'QIF Π',
            'QIF_Pi_cellavg_adapted':'QIF Π, cell-average trial',
            'QI_Lambda_nonconservative':'QI Λ, unbalanced flux'}
    for ax,form in zip(axs,['point','cell_average']):
        for method in methods[2:]:
            data=sorted((r for r in rows if r['method']==method and
                         r['formulation']==form),key=lambda r:int(r['root_n']))
            ax.loglog([2*int(r['root_n']) for r in data],
                      [float(r['L1']) for r in data],marker='o',
                      linestyle='--' if method=='QI_Lambda_nonconservative'
                                else '-',label=labels[method])
        for multiplier,label,style in [(1,'Uniform, same coarse h','--'),
                                       (2,'Uniform, same finest h',':')]:
            data=sorted((r for r in rows if r['formulation']==form and
                         r['method']==f"Uniform_N{multiplier*int(r['root_n'])}"),
                        key=lambda r:int(r['root_n']))
            ax.loglog([2*int(r['root_n']) for r in data],
                      [float(r['L1']) for r in data],color='black',
                      linestyle=style,marker='.',label=label)
        ax.set(xlabel='Finest x resolution',title=form.replace('_',' '))
        ax.grid(True,which='both',alpha=.25)
    axs[0].set_ylabel('Volume-weighted absolute L1 error')
    axs[1].legend(fontsize=7,loc='upper right')
    fig.suptitle('Independent 2D periodic x-SMR slab Helmholtz test')
    save(fig,'figure_2d_slab_convergence')

    fig,ax=plt.subplots(figsize=(5.7,3.6))
    for form,color in [('point','C0'),('cell_average','C1')]:
        data=sorted((r for r in rows if r['method']=='QI_Lambda_nonconservative'
                     and r['formulation']==form),
                    key=lambda r:int(r['root_n']))
        ax.loglog([int(r['root_n']) for r in data],
                  [float(r['interface_mean_abs_flux_mismatch']) for r in data],
                  marker='o',color=color,label=form.replace('_',' '))
    ax.set(xlabel='Root-grid resolution N',
           ylabel='Mean absolute coarse/fine flux difference',
           title='Nonconservative QI Λ: local interface mismatch')
    ax.grid(True,which='both',alpha=.25)
    ax.legend()
    save(fig,'figure_qi_flux_mismatch')

    fig,axs=plt.subplots(1,2,figsize=(10.2,3.7),sharey=True)
    for ax,contrast in zip(axs,[10,100]):
        variable2d=load(f'helmholtz_2d_variable{contrast}.csv')
        for method in ('LIF_Delta','LIF_littlePi','QIF_Lambda','QIF_Pi',
                       'QI_Lambda_nonconservative'):
            data=sorted((r for r in variable2d if r['method']==method),
                        key=lambda r:int(r['root_n']))
            ax.loglog([int(r['root_n']) for r in data],
                      [float(r['L1']) for r in data],marker='o',
                      linestyle='--' if method=='QI_Lambda_nonconservative'
                                else '-',label=labels[method])
        for multiplier,label,style in [(1,'Uniform, same coarse h','--'),
                                       (2,'Uniform, same finest h',':')]:
            data=sorted((r for r in variable2d if r['method']==
                         f"Uniform_N{multiplier*int(r['root_n'])}"),
                        key=lambda r:int(r['root_n']))
            ax.loglog([int(r['root_n']) for r in data],
                      [float(r['L1']) for r in data],color='black',
                      linestyle=style,marker='.',label=label)
        ax.set(xlabel='Root-grid resolution N',
               title=f'Smooth D(x), max/min={contrast}×')
        ax.grid(True,which='both',alpha=.25)
    axs[0].set_ylabel('Global absolute L1 error (point value)')
    axs[1].legend(fontsize=7,loc='upper right')
    save(fig,'figure_2d_variable_coefficient')

    oracle=load('face_oracle_3d.csv')
    variants=['LIF_Delta_additive','LIF_littlePi_tensor','QIF_Lambda_diagonal',
              'QIF_Pi_tensor','QIF_Pi_cellavg_adapted']
    fig,axs=plt.subplots(1,2,figsize=(10.3,3.6),sharey=True)
    for ax,values in zip(axs,['point','cell_average']):
        for variant in variants:
            data=sorted((r for r in oracle if r['variant']==variant and
                         r['values']==values),key=lambda r:int(r['root_n']))
            ax.loglog([int(r['root_n']) for r in data],
                      [float(r['mean_abs_flux_error']) for r in data],
                      marker='o',label=variant.replace('_',' '))
        ax.set(xlabel='Root-grid resolution',title=values.replace('_',' '))
        ax.grid(True,which='both',alpha=.25)
    axs[0].set_ylabel('Mean absolute local face-flux error')
    axs[1].legend(fontsize=7)
    fig.suptitle('3D oblique Fourier mode, one coarse/fine plane')
    save(fig,'figure_3d_local_flux')

    variable=load('variable_coefficient_1d.csv')
    fig,axs=plt.subplots(1,2,figsize=(10.1,3.6))
    for contrast,color in [(10.,'C0'),(100.,'C3')]:
        for method,style in [('LIF','-'),('QIF','--')]:
            data=sorted((r for r in variable if r['profile']=='smooth' and
                         float(r['contrast'])==contrast and r['method']==method),
                        key=lambda r:int(r['root_n']))
            axs[0].loglog([int(r['root_n']) for r in data],
                          [float(r['Linf']) for r in data],color=color,
                          linestyle=style,marker='o',label=f'{method}, {contrast:g}×')
            data=sorted((r for r in variable if r['profile']=='interface_peak' and
                         float(r['contrast'])==contrast and r['method']==method),
                        key=lambda r:int(r['root_n']))
            axs[1].plot([int(r['root_n']) for r in data],
                        [float(r['positive_offdiagonal_max']) for r in data],
                        color=color,linestyle=style,marker='o',
                        label=f'{method}, {contrast:g}×')
    axs[0].set(xlabel='Root-grid cells N',ylabel=r'$L_\infty$ error',
               title='Smooth variable coefficient')
    axs[1].set(xlabel='Root-grid cells N',
               ylabel='Largest positive off-diagonal entry',
               title='Narrow coefficient peak at interface')
    for ax in axs:
        ax.grid(True,which='both',alpha=.25)
        ax.legend(fontsize=7)
    save(fig,'figure_1d_variable_coefficient')

    athena=load('athena_littlepi_matched.csv')
    fig,(ax,ax_ratio)=plt.subplots(1,2,figsize=(9.5,3.7))
    athena_labels={'current':'Current additive tangent + two-point normal',
      'LIF_littlePi_coarse_tangent_trial':'Derived little-Π tangent + two-point normal',
      'QIF_Pi_cellavg_quadratic_trial':'Cell-average Π tangent + quadratic normal'}
    for method,label in athena_labels.items():
        data=sorted((r for r in athena if r['method']==method),
                    key=lambda r:int(r['root_n']))
        ax.loglog([int(r['root_n']) for r in data],
                  [float(r['L1']) for r in data],marker='o',label=label)
    ax.set(xlabel='Root-grid resolution N',
           ylabel='Global volume-weighted absolute L1 error',
           title='Matched-bin Athena++ 3D oblique SMR trial')
    ax.set_xticks([32,64],['32','64'])
    ax.grid(True,which='both',alpha=.25)
    ax.legend(fontsize=7)
    for method,color,label in [
       ('LIF_littlePi_coarse_tangent_trial','C1','Tangent only'),
       ('QIF_Pi_cellavg_quadratic_trial','C2','Quadratic normal+tangent')]:
        x=[];gain=[]
        for n in (32,64):
            baseline=next(float(r['L1']) for r in athena if r['root_n']==str(n)
                          and r['method']=='current')
            candidate=next(float(r['L1']) for r in athena if r['root_n']==str(n)
                           and r['method']==method)
            x.append(n);gain.append(100*(1-candidate/baseline))
        ax_ratio.plot(x,gain,marker='o',color=color,label=label)
        for n,value in zip(x,gain):
            ax_ratio.annotate(f'{value:.2f}%',(n,value),xytext=(4,4),
                              textcoords='offset points',fontsize=8)
    ax_ratio.set(xlabel='Root-grid resolution N',
                 ylabel='L1 reduction from current (%)',
                 title='Change from current method',ylim=(-5,100))
    ax_ratio.set_xticks([32,64],['32','64'])
    ax_ratio.grid(alpha=.25)
    ax_ratio.legend(fontsize=7,loc='center right')
    save(fig,'figure_athena_3method')

    html='''<!doctype html><html lang="ja"><meta charset="utf-8">
<title>WOR-216 Feng比較：独立試験の中間報告</title>
<style>body{font-family:system-ui,sans-serif;line-height:1.7;max-width:1050px;
margin:2em auto;padding:0 1em;color:#18212b}h1,h2{line-height:1.3}
figure{margin:2em 0}img{max-width:100%}figcaption{font-size:.94em;color:#374151}
table{border-collapse:collapse}td,th{padding:.4em .7em;border:1px solid #cbd5e1}
.note{background:#f0f7ff;padding:1em;border-left:4px solid #3984c5}</style>
<h1>WOR-216：Feng et al. (2018)粗細界面補間法の独立比較（中間報告）</h1>
<p>2026-12-11。publication solver・既定値・論文TeXは変更していない。
ここに示す1D/2D Helmholtz solverと3D face oracleはAthena++から独立した計算。
Athena++上で全方式を実行した結果ではない。</p>
<h2>何を比較したか</h2>
<p>Feng Fig. 4で著者が実際に採用したのは QIF Λ と LIF Δ。
QIF Π と LIF little-Π は代替stencil。現行NR-FLDの2D界面fluxは、係数一定かつ
positivity scaleが作動しないとき、LIF Δ のghost補間と代数的に一致する。
1Dでは現行の二点法はLIFと一致する。3D拡張は原論文に明示されていないので、
ここで扱う3D候補は独自導出である。</p>
<div class="note">Fengの数式はcell-center point valueを対象にする。
Athena++のErはcell average。点値用の高次式をそのままセル平均へ入れると、
局所face flux誤差が大きくなる。cell-average適応式は別候補として表示した。</div>
<figure><img src="figure_stencil_geometry.png"><figcaption>Feng Figure 4の4つの補間候補に対応する
独自の座標・係数図。青はcoarse、橙はfine、赤星はghost。全座標はfine cell幅で規格化。
各点の文字列はghost値への重み。界面は破線。</figcaption></figure>
<h2>一次元：原論文Table 1</h2>
<figure><img src="figure_1d_table1.png"><figcaption>QIF/LIFは原論文の丸め値と一致。
CIの印刷式（3.24）は一次関数を、（3.25）は定数を保持しない。
CI曲線は独立に導出した幾何学的三次式の代替値であり、原論文CIの再現ではない。</figcaption></figure>
<h2>二次元：直線の固定粗細境界</h2>
<p>周期領域 [0,1]×[0,1.75]、中央x-slabを1段細分化、製造解
1+0.05 cos[2π(x+y/1.75)]、β=D=1。各faceの数値fluxを隣接する
coarse/fineセルへ逆符号で入れ、共通fluxによる保存性を検査した。
横軸は最細x解像度。同じ粗セル幅と同じ最細幅のuniform controlを別々に表示。</p>
<figure><img src="figure_2d_slab_convergence.png"><figcaption>保存的な5方式はほぼ二次収束。
この滑らかな2D条件ではQIFが必ず最小誤差にはならず、点値ではLIF Δが最小。
セル平均ではQIF Πの適応式が最小だが、差は大きくない。
保存的な5方式ではSMRが同じ粗格子幅のuniformより良く、全面fine uniformより悪い。
破線のQIはfine ghostにQIF Λを使うがcoarse側fluxを別に作る非保存対照で、
N=32→64のL1収束は約一次に落ちる。</figcaption></figure>
<p>この共通face fluxによるassembled matrixでは、LIF Δのみが体積重み付きで機械精度まで対称で、
正の非対角係数も生じなかった。他候補には負の補間weightに由来する正の非対角係数がある。
これはこの独立したcomposite operatorの性質であり、FengのFAS全体の性質を表すものではない。</p>
<figure><img src="figure_qi_flux_mismatch.png"><figcaption>QIのcoarse/fine別々のface fluxは
局所では一致せず、格子を倍にすると差は概ね半分になる。今回の対称Fourier modeでは正負が打ち消し、
領域全体のsigned mass defectだけを見ると約10⁻¹²以下になる。局所の保存破れを隠すため、
faceごとの絶対差を評価した。</figcaption></figure>
<figure><img src="figure_2d_variable_coefficient.png"><figcaption>
滑らかな周期的D(x)=exp[ln(contrast) sin²(2πx)]の10倍・100倍係数を持つpoint-value製造解。
全方式で解は正、保存的方式は二次に近い収束だが、このモードではSMRの誤差が
同じ粗幅のuniformより大きい。LIF Δが最小で、高次ghost補間が最良とは限らない。
これは独立Helmholtz solverの結果で、非線形FLDの結論ではない。</figcaption></figure>
<h2>三次元：局所face flux</h2>
<p>既存WOR-216と同じ斜めFourier mode・格子・係数の局所oracle。
境界faceに解析解を入れ、各補間式で得るsubface fluxを解析face-average fluxと比較。
大域的なHelmholtz誤差とは別の指標。</p>
<figure><img src="figure_3d_local_flux.png"><figcaption>点値用QIF Λ/Πは点値では局所fluxの誤差が速く減る。
セル平均にそのまま適用すると利点が減る。セル平均適応QIF Πがこの条件の局所fluxでは最小。
この候補は既存のisolated Athena++ integrated prototypeに相当する。</figcaption></figure>
<h2>一次元：可変拡散係数</h2><figure><img src="figure_1d_variable_coefficient.png">
<figcaption>滑らかな10倍・100倍の係数では両方式とも二次収束する。
幅0.01の狭い係数ピークを粗細界面に置くと、粗いNでQIFの拡散行列に正の非対角成分が現れ、
対角優位性の十分条件が破れる。LIFではこの例で正の非対角成分は出ない。
ピークが未解像の条件では解の誤差も非常に大きく、この図を物理解の精度比較とは扱わない。</figcaption></figure>
<h2>Athena++：同一バイナリでの3D斜め波</h2>
<p>既存の二次法線＋coarse tangent試作を再利用し、同じバイナリ・入力で現行法と
法線二点差分のままcoarse tangentだけ変更した試行を追加した。root N=32/64、
一段SMR、12×0.00025 step、analytic backward-Euler cell averageを参照。
これは隔離実験sourceの結果であり、publication solverの新しい採用値ではない。</p>
<figure><img src="figure_athena_3method.png"><figcaption>coarse tangentのみの変更では
L1低下は約0.2～0.3%。法線をセル平均に整合した二次式へ変更した試作では
N=64のL1が現行の約1/7。全runで正値、収束、総Er保存、共通face flux相殺を確認。
点が各2つのみなので大域収束次数の強い主張はしない。</figcaption></figure>
<h2>現時点の判断</h2><p>高次補間を一律に採用する根拠はまだない。
保存的な共通face fluxは維持し、cell-averageに整合した補間を優先する。
二次元slabだけでcorner、可変係数、正値性、MG・FGMRESコスト、非線形FLDの
安全性は判定できない。これらの追加試験とAthena++の方式切替が次段階。</p>
<p>再生成：<code>python3 feng_1d_helmholtz.py --output results/table1_reproduction.csv</code>、
<code>python3 feng_2d_slab_helmholtz.py --output results/helmholtz_2d_slab.csv</code>、
<code>python3 feng_3d_face_oracle.py</code>、<code>python3 plot_preliminary.py</code>。</p>
</html>'''
    # Embed every figure so one downloaded HTML file works offline.
    html=re.sub(r'src="([^"]+\.png)"',
                lambda match: 'src="data:image/png;base64,'+
                base64.b64encode((OUT/match.group(1)).read_bytes()).decode()+'"',
                html)
    (OUT/'preliminary_report_ja.html').write_text(html)


if __name__=='__main__':main()
