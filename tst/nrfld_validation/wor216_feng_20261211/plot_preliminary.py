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

    literal=None
    if (OUT/'athena_literal_pi_matched.csv').exists():
        literal=load('athena_literal_pi_matched.csv')
        fig,(ax,ax_iter)=plt.subplots(1,2,figsize=(9.7,3.7))
        for mode,label,color in [('current_control','Current, same binary','C0'),
                                 ('literal_pi','Literal Feng QIF Π trial','C3')]:
            data=sorted((r for r in literal if r['method']==mode),
                        key=lambda r:int(r['root_n']))
            ns=[int(r['root_n']) for r in data]
            ax.semilogy(ns,[float(r['L1']) for r in data],color=color,
                        marker='o',label=label)
            ax_iter.plot(ns,[int(r['fgmres_total_iterations']) for r in data],
                         color=color,marker='o',label=label)
        ax.set(xlabel='Root-grid resolution N',
               ylabel='Global volume-weighted absolute L1',
               title='3D oblique SMR, analytic BE reference')
        ax_iter.set(xlabel='Root-grid resolution N',
                    ylabel='Total FGMRES iterations over 12 steps',
                    title='Linear solver work')
        for axis in (ax,ax_iter):
            axis.set_xticks([32,64],['32','64'])
            axis.grid(True,which='both',alpha=.25)
            axis.legend(fontsize=8)
        fig.tight_layout()
        save(fig,'figure_athena_literal_pi')

    lambda_rows=None
    if (OUT/'athena_lambda_matched.csv').exists():
        lambda_rows=load('athena_lambda_matched.csv')
        fig,(ax,ax_iter)=plt.subplots(1,2,figsize=(9.7,3.7))
        for method,label,color,marker in (
            ('current','Current','C0','o'),
            ('LIF_littlePi_tangent_trial','LIF little-Π tangent','C1','d'),
            ('QIF_Pi_point_trial','QIF Π point stencil','C3','s'),
            ('QIF_Lambda_point_trial','QIF Λ diagonal stencil','C2','^')):
            data=sorted((r for r in lambda_rows if r['method']==method),
                        key=lambda r:int(r['root_n']))
            ns=[int(r['root_n']) for r in data]
            ax.semilogy(ns,[float(r['L1']) for r in data],color=color,
                        marker=marker,label=label)
            ax_iter.plot(ns,[int(r['fgmres_total_iterations']) for r in data],
                         color=color,marker=marker,label=label)
        ax.set(xlabel='Root-grid resolution N',
               ylabel='Global volume-weighted absolute L1',
               title='3D oblique SMR, analytic BE reference')
        ax_iter.set(xlabel='Root-grid resolution N',
                    ylabel='Total FGMRES iterations over 12 steps',
                    title='Linear solver work')
        for axis in (ax,ax_iter):
            axis.set_xticks([32,64],['32','64'])
            axis.grid(True,which='both',alpha=.25)
            axis.legend(fontsize=8)
        fig.tight_layout()
        save(fig,'figure_athena_literal_lambda_pi')
        n64=[r for r in lambda_rows if r['root_n']=='64']
        fig,(ax_energy,ax_flux)=plt.subplots(1,2,figsize=(9.4,3.5))
        short={'current':'Current',
               'LIF_littlePi_tangent_trial':'little-Π',
               'QIF_Pi_point_trial':'QIF Π',
               'QIF_Lambda_point_trial':'QIF Λ'}
        names=[short[r['method']] for r in n64]
        ax_energy.bar(names,[float(r['energy_relative_drift']) for r in n64],
                      color=['C0','C1','C3','C2'])
        ax_flux.bar(names,[float(r['flux_mismatch_over_DAk']) for r in n64],
                    color=['C0','C1','C3','C2'])
        ax_energy.set(ylabel='Maximum relative total-Er drift',
                      title='Conservation, N=64')
        ax_flux.set(ylabel='Maximum common-face mismatch / D A |k|',
                    title='Coarse/fine flux equality, N=64')
        for axis in (ax_energy,ax_flux):
            axis.tick_params(axis='x',labelsize=8)
            axis.grid(axis='y',alpha=.25)
        fig.tight_layout()
        save(fig,'figure_athena_lambda_conservation')
        if (OUT/'athena_lambda_symmetry.csv').exists():
            symmetry=load('athena_lambda_symmetry.csv')
            fig,ax=plt.subplots(figsize=(6.3,3.5))
            names=['x↔y','x↔z','y reflection']
            differences=[float(r['max_abs_Er_difference']) for r in symmetry]
            ax.bar(names,differences,color=['C0','C1','C2'],width=.62)
            ax.axhline(np.finfo(float).eps,color='black',ls='--',lw=1,
                       label='double-precision machine epsilon')
            ax.set(ylabel='Maximum absolute difference in final Er',
                   title='QIF Λ: coordinate symmetry after remapping',
                   ylim=(0,3.5e-16))
            ax.legend(fontsize=8)
            ax.grid(axis='y',alpha=.25)
            fig.tight_layout()
            save(fig,'figure_athena_lambda_symmetry')

    highr_reference=None
    if (OUT/'athena_highR_uniform_reference.csv').exists():
        highr_reference=load('athena_highR_uniform_reference.csv')
        names=['Uniform N32','SMR current','SMR little-Π',
               'SMR QIF Π','SMR QIF Λ','Uniform N64']
        order=['uniform_N32','smr_current','smr_littlepi',
               'smr_qif_pi','smr_qif_lambda','uniform_N64']
        data={r['case']:r for r in highr_reference}
        fig,ax=plt.subplots(figsize=(8.7,3.9))
        positions=np.arange(len(order))
        ax.semilogy(positions,[float(data[x]['L1_vs_N128']) for x in order],
                    color='C0',marker='o',linestyle='none',
                    label='Difference from uniform N128')
        ax.semilogy(positions,[float(data[x]['L1_vs_Richardson']) for x in order],
                    color='C3',marker='s',fillstyle='none',linestyle='none',
                    label='Difference from two-grid Richardson estimate')
        ax.set_xticks(positions,names,rotation=20,ha='right')
        ax.set(ylabel='Global volume-weighted absolute L1 difference',
               title='Variable-limiter FLD: cell averages at t=3×10⁻⁷')
        ax.grid(axis='y',which='both',alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        save(fig,'figure_athena_highR_uniform_reference')

    varcoeff_reference=None
    if (OUT/'athena_varcoeff10_uniform_reference.csv').exists():
        varcoeff_reference=load('athena_varcoeff10_uniform_reference.csv')
        data={r['case']:r for r in varcoeff_reference}
        order=['uniform_N32','smr_current','smr_littlepi',
               'smr_qif_pi','smr_qif_lambda','uniform_N64']
        names=['Uniform N32','SMR current','SMR little-Π',
               'SMR QIF Π','SMR QIF Λ','Uniform N64']
        fig,ax=plt.subplots(figsize=(8.7,3.9))
        x=np.arange(len(order))
        ax.semilogy(x,[float(data[k]['L1_vs_N128']) for k in order],
                    marker='o',linestyle='none',color='C0',
                    label='Difference from uniform N128')
        ax.semilogy(x,[float(data[k]['L1_vs_Richardson']) for k in order],
                    marker='s',fillstyle='none',linestyle='none',color='C3',
                    label='Difference from Richardson estimate')
        ax.set_xticks(x,names,rotation=20,ha='right')
        ax.set(ylabel='Global volume-weighted absolute L1 difference',
               title='Smooth 10× opacity contrast: cell averages at t=0.003')
        ax.grid(axis='y',which='both',alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        save(fig,'figure_athena_varcoeff10_reference')

    varcoeff100_reference=None
    if (OUT/'athena_varcoeff100_uniform_reference.csv').exists():
        varcoeff100_reference=load('athena_varcoeff100_uniform_reference.csv')
        data10={r['case']:r for r in varcoeff_reference}
        data100={r['case']:r for r in varcoeff100_reference}
        order=['uniform_N32','smr_current','smr_littlepi',
               'smr_qif_pi','smr_qif_lambda','uniform_N64']
        names=['Uniform N32','SMR current','SMR little-Π',
               'SMR QIF Π','SMR QIF Λ','Uniform N64']
        fig,axs=plt.subplots(1,2,figsize=(11.3,4.0),sharey=True)
        for ax,contrast,data in zip(axs,(10,100),(data10,data100)):
            x=np.arange(len(order))
            ax.semilogy(x,[float(data[k]['L1_vs_N128']) for k in order],
                        marker='o',linestyle='none',color='C0',
                        label='vs uniform N128')
            ax.semilogy(x,[float(data[k]['L1_vs_Richardson']) for k in order],
                        marker='s',fillstyle='none',linestyle='none',color='C3',
                        label='vs Richardson estimate')
            ax.set_xticks(x,names,rotation=34,ha='right',fontsize=8)
            ax.set(title=f'Smooth opacity contrast {contrast}×')
            ax.grid(axis='y',which='both',alpha=.25)
        axs[0].set_ylabel('Global volume-weighted absolute L1 difference')
        axs[0].legend(fontsize=8,loc='lower left')
        fig.tight_layout()
        save(fig,'figure_athena_varcoeff10_100_reference')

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
<p>原論文：<a href="https://doi.org/10.1016/j.jcp.2017.09.065">Feng et al. (2018), JCP 352, 463–497</a>。
固定publication sourceはcommit <code>54494e9ee31c8abf87e2a7b9429748516383dd5d</code>、
<code>src</code> tree <code>62db17d416cd7f2e733b134d95f939a7c33746cf</code>。
後半のAthena++比較は別の隔離実験sourceで実行した。</p>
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
<figure><img src="figure_2d_signed_error_maps.png"><figcaption>同じ独立2D系のroot N=64について、
解析的なセル平均参照解からの符号付き誤差。黒破線がx=0.25/0.75の粗細界面。
色の絶対値は対数、赤と青で符号を区別し、全方式で同じ範囲を使用する。
QIFとLIFで誤差の位相・境界への集中の仕方が異なる。面全体のL1だけでは
見えない局所分布を示す。領域別L1と全体への寄与は
<code>helmholtz_2d_regional_errors.csv</code>に保存した。</figcaption></figure>
<figure><img src="figure_2d_regional_error_contributions.png"><figcaption>
左はcoarse/fine領域、右は各界面から2/N以内のbandとそれ以外がglobal L1に
占める割合。各棒は100%に規格化される。ここで比較するのは各領域の
<em>global L1への寄与</em>で、領域内平均L1の大小とは異なる。
bandの物理幅はNに依存するため、この割合をそのまま空間収束次数と解釈しない。
</figcaption></figure>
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
    if literal is not None:
        by={(int(row['root_n']),row['method']):row for row in literal}
        entries=[]
        for n in (32,64):
            current=by[(n,'current_control')]
            trial=by[(n,'literal_pi')]
            gain=float(current['L1'])/float(trial['L1'])
            entries.append(f'<tr><td>{n}</td><td>{float(current["L1"]):.5e}</td>'
                           f'<td>{float(trial["L1"]):.5e}</td><td>{gain:.2f}×</td>'
                           f'<td>{trial["fgmres_total_iterations"]}</td></tr>')
        supplement='''<h2>Athena++：原論文の点値QIF Πをセル平均へ直接適用</h2>
<p>隔離branchに環境変数で切り替える試験実装を追加した。これはFengの
点値用QIF Πをセル平均のErへそのまま適用する比較であり、先述の
セル平均適応QIF Πとは別手法。各Nで現行法と同一のsource・binary・inputを使用。
両者とも共通face fluxと同じSchur Jvを使用する。XDのshared nodeと診断I/Oを
伴うため、記録したwall timeを性能順位に用いない。</p>
<figure><img src="figure_athena_literal_pi.png"><figcaption>左は解析的BEセル平均参照解との
大域L1、右は12 step合計FGMRES反復。点値用QIF Πはこの滑らかな問題では
誤差を下げるが、セル平均適応式とは異なる結果になる。</figcaption></figure>
<table><tr><th>Root N</th><th>現行 L1</th><th>点値QIF Π L1</th><th>誤差低下率</th>
<th>点値QIF Π FGMRES総反復</th></tr>'''+''.join(entries)+'''</table>
<p>全runの入力・binary/source SHA、Er正値性、保存誤差、粗細flux相殺、
Newton/FGMRES反復は<code>athena_literal_pi_matched.csv</code>を参照。
領域別誤差は<code>athena_literal_pi_regions.csv</code>。
一stepのglobal finite-difference Jv検証では、ε=1e−4の粗細face領域で
相対L2差が約8.5e−13（滑らかな方向）だった。</p>'''
        html=html.replace('<h2>現時点の判断</h2>',
                          supplement+'<h2>現時点の判断</h2>')
    if lambda_rows is not None:
        by={(int(row['root_n']),row['method']):row for row in lambda_rows}
        entries=[]
        for n in (32,64):
            current=by[(n,'current')]
            little=by[(n,'LIF_littlePi_tangent_trial')]
            pi=by[(n,'QIF_Pi_point_trial')]
            lam=by[(n,'QIF_Lambda_point_trial')]
            entries.append(f'<tr><td>{n}</td><td>{float(current["L1"]):.5e}</td>'
                           f'<td>{float(little["L1"]):.5e}</td>'
                           f'<td>{float(pi["L1"]):.5e}</td>'
                           f'<td>{float(lam["L1"]):.5e}</td>'
                           f'<td>{current["fgmres_total_iterations"]} / '
                           f'{little["fgmres_total_iterations"]} / '
                           f'{pi["fgmres_total_iterations"]} / '
                           f'{lam["fgmres_total_iterations"]}</td></tr>')
        supplement='''<h2>Athena++：同一バイナリの4方式比較</h2>
<p>点値用QIF Λの二次元斜めstencilを三次元の対角線へ拡張した隔離試験。
Λは斜めfine-cellを2層目まで読むため、現在のXD試験ではNGHOST=2、
slab沿いの隣接MeshBlockが同じrefinement levelの配置に限定した。
corner、edge、regridを含む一般AMRへの適用は未検証。</p>
<figure><img src="figure_athena_literal_lambda_pi.png"><figcaption>同一source・binary・入力で
現行法、粗格子接線補間によるLIF little-Π、原論文点値QIF Π、
独自3D対角拡張QIF Λを比較。
滑らかな3D斜め波では高次法が誤差を下げる一方、FGMRES反復は増加する。
wall timeは共用ノードと診断出力のため性能比較に使わない。</figcaption></figure>
<table><tr><th>Root N</th><th>現行 L1</th><th>little-Π L1</th>
<th>QIF Π L1</th><th>QIF Λ L1</th>
<th>FGMRES反復（現行/little-Π/Π/Λ）</th></tr>'''+''.join(entries)+'''</table>
<figure><img src="figure_athena_lambda_conservation.png"><figcaption>
同じN=64の総輻射エネルギー相対driftと、共有する粗細face fluxの
正規化不一致。すべて丸め誤差近傍。最小Erは全方式で0.9506より大きく、
正値性を保った。これらの小さい数値は本試験の結果であり、
不連続係数や非線形FLDの証明ではない。</figcaption></figure>
<p>N=32のΛ試験は16 MPI ranksと32 MPI ranksで最終HDFの値がビット単位で一致。
同試験の有限差分Jvは粗細face領域の相対L2差が約10⁻¹²。
CSV、入力、binary SHA、Slurm logと実行sourceはGitHubおよびローカルの保存先に記録。</p>'''
        sample=by[(32,'current')]
        input32=sample['input_sha256']
        input64=by[(64,'current')]['input_sha256']
        supplement+=f'''<p>実行source commit <code>{sample['source_commit']}</code>、
src tree <code>{sample['source_tree']}</code>、binary SHA-256
<code>{sample['binary_sha256']}</code>。入力SHA-256はN32
<code>{input32}</code>、N64 <code>{input64}</code>。
条件はXD2000、32 MPI ranks、root N32/64、finest N64/128、
一段固定SMR、立方MeshBlock 8³、12×2.5×10⁻⁴ step、t=0.003、
Newton/FGMRES threshold各10⁻¹⁰、一定opacity・λ=1/3、radiation-only。
最終場はanalytic backward-Euler cell averageと比較した。</p>'''
        if (OUT/'athena_lambda_symmetry.csv').exists():
            supplement+='''<figure><img src="figure_athena_lambda_symmetry.png">
<figcaption>ΛのN=32最終Erを座標軸の置換・反射で元の座標に戻した後の
最大絶対差。各場合451,584セルで2.22×10⁻¹⁶、doubleのmachine epsilon。
MPI ranks変更では最終HDFはビット単位で一致した。これらは試したslab
形状での対称性であり、corner/edgeの検証ではない。</figcaption></figure>'''
        html=html.replace('<h2>現時点の判断</h2>',
                          supplement+'<h2>現時点の判断</h2>')
    low_r_path=OUT/'athena_variable_limiter_pilot.csv'
    high_r_path=OUT/'athena_variable_limiter_highR_pilot.csv'
    if low_r_path.exists() and high_r_path.exists():
        entries=[]
        for label,filename in [('拡散極限','athena_variable_limiter_pilot.csv'),
                               ('R≈1–3','athena_variable_limiter_highR_pilot.csv')]:
            for row in load(filename):
                entries.append(f'<tr><td>{label}</td><td>{row["method"]}</td>'
                               f'<td>{row["newton_iterations_total"]}</td>'
                               f'<td>{row["fgmres_iterations_total"]}</td>'
                               f'<td>{float(row["min_Er"]):.4f}</td>'
                               f'<td>{float(row["radiation_energy_relative_drift"]):.2e}</td>'
                               f'<td>{float(row["L1_difference_vs_current"]):.2e}</td></tr>')
        supplement='''<h2>非線形flux limiterの小規模試験</h2>
<p>同じN32固定SMR・32 MPI ranks・12 step、同一binaryで4方式を比較した。
最初の試験は<code>fixed_flux_limiter=false</code>でもセル中心で推定した
R=|∇Er|/(σR Er)の最大が2.9×10⁻⁴に過ぎず、実質的に拡散極限である。
次はopacityとdtを各10⁴分の1にし、Rの中央値1.87、最大2.90を得た。
これから推定されるlimiterは約0.256、0.212であり、1/3から離れている。
ただし実際の陰解法で使われたface係数そのものを計測した値ではない。</p>
<table><tr><th>試験</th><th>方式</th><th>Newton合計</th><th>FGMRES合計</th>
<th>最小Er</th><th>総Er相対drift</th><th>現行法とのL1差</th></tr>'''+''.join(entries)+'''</table>
<p>全runは収束し、保存した初期・最終Erは正。中間stepの最小Erは未出力。
右端は方式間の差であり<strong>精度誤差ではない</strong>。
非線形FLDに解析的Fourier参照解はなく、精度順位には独立した高解像度参照解が要る。
今回のwall timeは共用ノードと診断I/Oを含むため性能順位に使わない。
入力・source/binary SHA、Slurm 362590/362591、HDF manifestは
<code>results/provenance/variable_limiter/</code>を参照。</p>'''
        html=html.replace('<h2>現時点の判断</h2>',
                          supplement+'<h2>現時点の判断</h2>')
    if highr_reference is not None:
        rows={row['case']:row for row in highr_reference}
        names=[('uniform_N32','Uniform N32'),('smr_current','SMR current'),
               ('smr_littlepi','SMR little-Π'),('smr_qif_pi','SMR QIF Π'),
               ('smr_qif_lambda','SMR QIF Λ'),('uniform_N64','Uniform N64')]
        entries=''.join(f'<tr><td>{label}</td>'
                        f'<td>{float(rows[key]["L1_vs_N128"]):.3e}</td>'
                        f'<td>{float(rows[key]["L1_vs_Richardson"]):.3e}</td></tr>'
                        for key,label in names)
        supplement='''<h2>非線形FLD：uniform参照解との体積平均比較</h2>
<p>別の同一binary計算でuniform N64とN128をt=3×10⁻⁷まで進めた。
各SMRセルが覆うN128の全セルを保守的に平均して比較する。
もう一つの値はN64/N128から二次空間誤差を仮定して作った
Richardson推定値であり、厳密解ではない。初期場を同じセルへ平均すると
全方式の最大差は2.23×10⁻¹⁵以下で、初期値の格子間不一致はない。</p>
<figure><img src="figure_athena_highR_uniform_reference.png"><figcaption>
同じ物理時刻・初期条件・limiter設定での輻射エネルギーの差。
uniform N32はSMRの粗いセル幅、uniform N64はSMRの最細セル幅に相当する。
点は解析解に対する誤差ではなくuniform数値参照解との差を表す。</figcaption></figure>
<table><tr><th>格子・方式</th><th>L1 vs uniform N128</th>
<th>L1 vs Richardson推定</th></tr>'''+entries+'''</table>
<p>N128参照解の誤差は未評価。uniform N64とN128のL1差は
上表のuniform N64行に示す。定量的な順位はこの参照解依存性を含めて読む。
界面から各0.0625の帯は全体積の25%だが、global L1への寄与は
現行SMRで87.4%、QIF Πで72.0%、QIF Λで74.2%。帯の外のSMR平均誤差は
どの方式も約5.0×10⁻⁶で、uniform N32の8.29×10⁻⁶より小さい。
この試験では界面付近がSMRのglobal誤差を支配する。
入力、source/binary SHA、Slurm jobはCSVとprovenanceに保存。</p>'''
        html=html.replace('<h2>現時点の判断</h2>',
                          supplement+'<h2>現時点の判断</h2>')
    if varcoeff_reference is not None:
        data={r['case']:r for r in varcoeff_reference}
        keys=[('uniform_N32','Uniform N32'),('smr_current','SMR current'),
              ('smr_littlepi','SMR little-Π'),('smr_qif_pi','SMR QIF Π'),
              ('smr_qif_lambda','SMR QIF Λ'),('uniform_N64','Uniform N64')]
        entries=''.join(f'<tr><td>{label}</td>'
                        f'<td>{float(data[key]["L1_vs_N128"]):.3e}</td>'
                        f'<td>{float(data[key]["interface_band_fraction_of_global_L1_vs_N128"]):.1%}</td></tr>'
                        for key,label in keys)
        supplement='''<h2>滑らかな10倍可変係数のAthena++比較</h2>
<p>隔離pgenの明示的なopt-inで斜め波と滑らかな密度slabを同時に初期化。
σRは約1.60×10⁴～1.60×10⁵、flux limiterは固定1/3。
輻射のみを12×2.5×10⁻⁴ step進め、同一新binaryのuniform N32/64/128を数値参照とした。
N128から各SMRセルへの体積平均によるErのL1差を示す。
初期Erセル平均の最大差は4.44×10⁻¹⁶。</p>
<figure><img src="figure_athena_varcoeff10_reference.png"><figcaption>
同じ粗幅のuniform N32と同じ最細幅のuniform N64を併記。
二次Richardson推定との比較も別の点で示す。</figcaption></figure>
<table><tr><th>格子・方式</th><th>L1 vs uniform N128</th>
<th>界面帯（体積25%）のL1寄与率</th></tr>'''+entries+'''</table>
<p>QIF Π/Λは現行法よりglobal差を約4–5%低減したが、
このケースでも粗幅uniform N32の差より大きい。
高Rの一定opacity試験とは改善幅が異なり、高次stencilの一律な優位性はない。
全runは収束し、保存した初期・最終Erは正。一般AMR corner/edgeと
不連続係数についての結論は出していない。</p>'''
        html=html.replace('<h2>現時点の判断</h2>',
                          supplement+'<h2>現時点の判断</h2>')
    if varcoeff100_reference is not None:
        data={r['case']:r for r in varcoeff100_reference}
        methods=[('uniform_N32','Uniform N32'),('smr_current','SMR current'),
                 ('smr_littlepi','SMR little-Π'),('smr_qif_pi','SMR QIF Π'),
                 ('smr_qif_lambda','SMR QIF Λ'),('uniform_N64','Uniform N64')]
        entries=''.join(f'<tr><td>{label}</td>'
                        f'<td>{float(data[key]["L1_vs_N128"]):.3e}</td>'
                        f'<td>{float(data[key]["refined_region_L1_mean_vs_N128"]):.3e}</td>'
                        f'<td>{float(data[key]["outside_refined_region_L1_mean_vs_N128"]):.3e}</td></tr>'
                        for key,label in methods)
        supplement='''<h2>100倍contrastへの拡張</h2>
<p>10倍と同じ滑らかなtanh密度分布・時刻・solver設定を保ち、
内側密度のみ100へ変更した。出力σRは約1.61×10⁴～1.60×10⁶。
1-step pilot、SMR 4方式の12-step、uniform N32/64/128の12-stepがすべて収束。
初期Erのセル平均はuniform N128に対し最大4.44×10⁻¹⁶で一致。</p>
<figure><img src="figure_athena_varcoeff10_100_reference.png"><figcaption>
10倍と100倍のglobal Er L1差を同じ縦軸で比較。各panel内でuniform N128と
二次Richardson推定の二つの数値参照を示す。正確な解析解ではない。</figcaption></figure>
<table><tr><th>100倍の格子・方式</th><th>global L1 vs N128</th>
<th>refined内の平均絶対差</th><th>refined外の平均絶対差</th></tr>'''+entries+'''</table>
<p>100倍ではQIFによるglobal改善は1%未満。refined内はQIFで改善しても、
非refined半領域の誤差約1.31×10⁻⁵がglobal値を支配する。
体積25%の界面帯の寄与は約21%で、10倍ケースの約61–63%と異なる。
高次界面補間だけで全体誤差を解決できる条件ではない。
現行とQIF Λのglobal差4.21×10⁻⁸はuniform N64/N128間の差8.997×10⁻⁷より小さく、
この小幅な改善だけで実用方式を選ぶ根拠にはならない。</p>'''
        html=html.replace('<h2>現時点の判断</h2>',
                          supplement+'<h2>現時点の判断</h2>')
    # Embed every figure so one downloaded HTML file works offline.
    html=re.sub(r'src="([^"]+\.png)"',
                lambda match: 'src="data:image/png;base64,'+
                base64.b64encode((OUT/match.group(1)).read_bytes()).decode()+'"',
                html)
    (OUT/'preliminary_report_ja.html').write_text(html)


if __name__=='__main__':main()
