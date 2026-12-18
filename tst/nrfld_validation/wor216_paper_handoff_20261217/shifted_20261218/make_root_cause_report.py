#!/usr/bin/env python3
"""Build a self-contained Japanese report for the shifted fixed-SMR study."""
from __future__ import annotations

import argparse
import base64
import csv
import html
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

POSITIONS=('face','coarse','diagonal','corner')
JP={'face':'面上','coarse':'粗格子側','diagonal':'斜め','corner':'角'}
COL={'uniform':'#315f8f','control':'#bd6b24','moved':'#33826b',
     'tangent_on':'#bd6b24','tangent_off':'#8a648f','guarded':'#33826b'}
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
    'font.size':9,'axes.labelsize':10,'legend.fontsize':8,'xtick.labelsize':8,
    'ytick.labelsize':8,'axes.linewidth':.8,'lines.linewidth':1.4,'pdf.fonttype':42})


def read(path):
    return list(csv.DictReader(path.open(newline=''))) if path.exists() else []


def number(rows, filters, column):
    values=[float(r[column]) for r in rows if all(r[k]==v for k,v in filters.items()) and r.get('error','')=='']
    return median(values) if values else float('nan')


def save(fig,out,name):
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight',pad_inches=.12)
    fig.savefig(out/f'{name}.png',dpi=210,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)


def embedded(out,name):
    path=out/f'{name}.png'
    if not path.exists():return ''
    return f'<img alt="{html.escape(name)}" src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}">'


def setup_plot(out):
    centers={'face':(.25,.5,.5),'coarse':(.125,.5,.5),
             'diagonal':(.375,.625,.375),'corner':(.25,.25,.25)}
    boxes={'face':((0,.5),(.25,.75),(.25,.75)),
           'coarse':((0,.5),(.25,.75),(.25,.75)),
           'diagonal':((.125,.625),(.375,.875),(.125,.625)),
           'corner':((0,.5),(0,.5),(0,.5))}
    x=np.linspace(0,1,300);y=x.copy();xx,yy=np.meshgrid(x,y)
    fig,axes=plt.subplots(2,4,figsize=(10.5,5.2),layout='constrained')
    for j,pos in enumerate(POSITIONS):
        for i,method in enumerate(('control','moved')):
            ax=axes[i,j];cx,cy,cz=centers[pos]
            dx=((xx-cx+.5)%1)-.5;dy=((yy-cy+.5)%1)-.5
            field=np.exp(-(dx*dx+dy*dy)/(2*.06**2))
            ax.imshow(field,extent=(0,1,0,1),origin='lower',vmin=0,vmax=1,cmap='magma')
            (xmin,xmax),(ymin,ymax),_=(((.25,.75),)*3 if method=='control' else boxes[pos])
            ax.add_patch(plt.Rectangle((xmin,ymin),xmax-xmin,ymax-ymin,fill=False,
                                       edgecolor='cyan',linewidth=1.5))
            ax.plot(cx,cy,'wo',ms=3)
            ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',title=f'{pos}: {method}',xlabel='x',ylabel='y')
    save(fig,out,'setup_patch_placement')


def placement_plots(original,placement,regions,out):
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.5),layout='constrained',sharey=True)
    for ax,grid,u in zip(axes,('s32','s64'),('u40','u80')):
        x=np.arange(4)
        for method,offset,width in (('uniform',-.24,.23),('control',0,.23),('moved',.24,.23)):
            if method=='uniform':
                y=[number(original,dict(position=p,case=u),'L1_median') for p in POSITIONS]
            else:y=[number(placement,dict(position=p,grid=grid,method=method),'L1') for p in POSITIONS]
            ax.bar(x+offset,y,width,label=method,color=COL[method])
        ax.set(yscale='log',xticks=x,xticklabels=POSITIONS,title=grid.replace('s','S')+' / '+str(int(grid[1:])*2),
               ylabel='Volume-weighted absolute L1 error')
        ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',which='both',alpha=.2);ax.set_axisbelow(True)
    axes[1].legend(frameon=False,ncol=3,loc='upper right')
    save(fig,out,'placement_accuracy')

    fig,axes=plt.subplots(1,2,figsize=(10.5,3.3),layout='constrained',sharey=True)
    for ax,grid in zip(axes,('s32','s64')):
        x=np.arange(4)
        for method,offset in (('control',-.16),('moved',.16)):
            y=[number(placement,dict(position=p,grid=grid,method=method),'fgmres_iterations') for p in POSITIONS]
            ax.bar(x+offset,y,.3,label=method,color=COL[method])
        ax.set(xticks=x,xticklabels=POSITIONS,title=grid.replace('s','S')+' / '+str(int(grid[1:])*2),
               ylabel='FGMRES iterations / 12 steps')
        ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[1].legend(frameon=False)
    save(fig,out,'placement_iterations')

    fig,ax=plt.subplots(figsize=(8.4,3.8),layout='constrained')
    labels=[];bottom=[];x=[]
    for pos in POSITIONS:
        for method in ('control','moved'):
            labels.append(f'{pos}\n{method}');x.append(len(x))
    keys=('coarse_far','coarse_band','fine_band','fine_far')
    colors=('#315f8f','#8cb4d5','#d9a16c','#aa531a')
    floor=np.zeros(len(x))
    for key,color in zip(keys,colors):
        vals=[number(regions,dict(position=p,grid='s64',method=m),'L1_share_'+key)
              for p in POSITIONS for m in ('control','moved')]
        ax.bar(x,vals,bottom=floor,label=key.replace('_',' '),color=color,width=.7)
        floor+=np.array(vals)
    ax.set(xticks=x,xticklabels=labels,ylim=(0,1),ylabel='Share of global L1 error')
    ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.23))
    save(fig,out,'placement_error_budget')


def guard_plot(rows,out):
    if not rows:return
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.5),layout='constrained',sharey=True)
    for ax,grid in zip(axes,('s32','s64')):
        x=np.arange(5)
        for mode,offset in (('tangent_off',-.24),('tangent_on',0),('guarded',.24)):
            y=[number(rows,dict(position=p,grid=grid,method=mode),'L1')
               for p in ('center',)+POSITIONS]
            ax.bar(x+offset,y,.23,label=mode,color=COL[mode])
        ax.set(yscale='log',xticks=x,xticklabels=('center',)+POSITIONS,
               title=grid.replace('s','S')+' / '+str(int(grid[1:])*2),
               ylabel='Volume-weighted absolute L1 error')
        ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',which='both',alpha=.2);ax.set_axisbelow(True)
    axes[1].legend(frameon=False,ncol=3,loc='upper right')
    save(fig,out,'interface_modes_accuracy')

    fig,axes=plt.subplots(1,2,figsize=(10.5,3.3),layout='constrained',sharey=True)
    for ax,grid in zip(axes,('s32','s64')):
        x=np.arange(5)
        for mode,offset in (('tangent_off',-.24),('tangent_on',0),('guarded',.24)):
            y=[number(rows,dict(position=p,grid=grid,method=mode),'fgmres_iterations')
               for p in ('center',)+POSITIONS]
            ax.bar(x+offset,y,.23,label=mode,color=COL[mode])
        ax.set(xticks=x,xticklabels=('center',)+POSITIONS,
               title=grid.replace('s','S')+' / '+str(int(grid[1:])*2),
               ylabel='FGMRES iterations / 12 steps')
        ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[1].legend(frameon=False,ncol=3)
    save(fig,out,'interface_modes_iterations')


def profile_plot(rows,out):
    if not rows:return
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.3),layout='constrained',sharey=True)
    for ax,pos in zip(axes,('center','diagonal')):
        grid='s64';modes=('tangent_off','tangent_on','guarded')
        samples=[[float(r['timer_no_output_wall_s_per_step']) for r in rows
                  if r['position']==pos and r['grid']==grid and r['mode']==m and r.get('error','')=='']
                 for m in modes]
        med=np.array([median(s) for s in samples])
        lo=np.array([min(s) for s in samples]);hi=np.array([max(s) for s in samples])
        ax.bar(np.arange(3),med,yerr=np.vstack((med-lo,hi-med)),capsize=2,
               error_kw={'linewidth':.9},color=[COL[m] for m in modes],width=.65)
        ax.set(xticks=np.arange(3),xticklabels=modes,title=f'{pos}: S64/128',
               ylabel='Measured wall seconds / step')
        ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    save(fig,out,'profile_wall')


def tuning_plot(profile, mg2, tune, out):
    if not mg2 or not tune:return
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.4),layout='constrained',sharey=True)
    labels=('baseline','MG ×2','smooth 1+1','cache','smooth+cache')
    for ax,mode in zip(axes,('tangent_on','guarded')):
        groups=[
            [r for r in profile if r['position']=='diagonal' and r['grid']=='s64' and r['mode']==mode],
            [r for r in mg2 if r['mode']==mode],
            *[[r for r in tune if r['mode']==mode and r['variant']==v]
              for v in ('smooth11','cache','smooth11_cache')]]
        med=[];low=[];high=[]
        for group in groups:
            sample=[float(r['timer_no_output_wall_s_per_step']) for r in group if r.get('error','')=='']
            med.append(median(sample));low.append(min(sample));high.append(max(sample))
        med=np.asarray(med)
        ax.bar(np.arange(5),med,yerr=np.vstack((med-low,np.asarray(high)-med)),
               width=.7,capsize=2,color=COL[mode])
        ax.set(xticks=np.arange(5),xticklabels=labels,title=mode,
               ylabel='Measured wall seconds / step')
        ax.tick_params(axis='x',rotation=25);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    save(fig,out,'mg_tuning_wall')


def face_loop_plot(original8,face8,original16,face16,out):
    if not original8 or not face8 or not original16 or not face16:return
    groups=((original16,face16),(original8,face8))
    fig,ax=plt.subplots(figsize=(6.6,3.7),layout='constrained')
    for i,(before,after) in enumerate(groups):
        for j,rows in enumerate((before,after)):
            sample=[float(r['timer_no_output_wall_s_per_step']) for r in rows
                    if r['mode']=='control' and r.get('error','')=='']
            m=median(sample)
            ax.bar(i*3+j,m,width=.75,color=('#bd6b24','#33826b')[j],
                   yerr=[[m-min(sample)],[max(sample)-m]],capsize=2)
    ax.set(xticks=[.5,3.5],xticklabels=['120 blocks × 16³','960 blocks × 8³'],
           ylabel='Measured wall seconds / step')
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.legend(handles=[plt.Rectangle((0,0),1,1,color='#bd6b24'),
                       plt.Rectangle((0,0),1,1,color='#33826b')],
              labels=['Original traversal','Face-only traversal'],frameon=False)
    save(fig,out,'face_loop_isolation')


def table(rows,columns):
    s='<table><thead><tr>'+''.join(f'<th>{html.escape(h)}</th>' for h,_ in columns)+'</tr></thead><tbody>'
    for row in rows:s+='<tr>'+''.join(f'<td>{v(row)}</td>' for _,v in columns)+'</tr>'
    return s+'</tbody></table>'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path)
    ap.add_argument('--original-summary',type=Path,default=Path('/mnt/d/output/simulation/wor216_shifted_pulse_20261218/results/summary.csv'))
    args=ap.parse_args()
    root=args.root;results=root/'results';out=root/'report';out.mkdir(parents=True,exist_ok=True)
    original=read(args.original_summary)
    placement=read(results/'placement_metrics.csv');regions=read(results/'placement_region_budget.csv')
    guard=read(results/'guard_metrics.csv');profile=read(results/'profile_metrics.csv')
    mg2=read(results/'mg_metrics.csv');tune=read(results/'mg_tune_runs_metrics.csv')
    stability=read(results/'stability_summary.csv')
    original8=read(results/'placement_profile_runs_metrics.csv')
    original16=read(results/'block_profile_metrics.csv')
    face8=read(results/'face_loop_profile_metrics.csv')
    face16=read(results/'face_loop_block16_profile_metrics.csv')
    fixed=read(results/'fixed_hydro_metrics.csv')
    memory=read(results/'slurm_memory_mapped.csv')
    setup_plot(out);placement_plots(original,placement,regions,out)
    guard_plot(guard,out);profile_plot(profile,out);tuning_plot(profile,mg2,tune,out)
    face_loop_plot(original8,face8,original16,face16,out)
    rows=[]
    for pos in POSITIONS:
        for grid,u in (('s32','u40'),('s64','u80')):
            uni=number(original,dict(position=pos,case=u),'L1_median')
            finest=number(original,dict(position=pos,case='u64' if grid=='s32' else 'u128'),'L1_median')
            ctrl=number(placement,dict(position=pos,grid=grid,method='control'),'L1')
            moved=number(placement,dict(position=pos,grid=grid,method='moved'),'L1')
            rows.append(dict(pos=pos,grid=grid,uniform=uni,finest=finest,control=ctrl,moved=moved,
                             reduction=ctrl/moved,vs_uniform=moved/uni,vs_finest=moved/finest,
                             fg_control=number(placement,dict(position=pos,grid=grid,method='control'),'fgmres_iterations'),
                             fg_moved=number(placement,dict(position=pos,grid=grid,method='moved'),'fgmres_iterations')))
    placement_table=table(rows,[('Pulse',lambda r:r['pos']),('Grid',lambda r:r['grid']),
        ('Uniform equal cells L1',lambda r:f"{r['uniform']:.3e}"),('SMR original L1',lambda r:f"{r['control']:.3e}"),
        ('SMR moved L1',lambda r:f"{r['moved']:.3e}"),('Original / moved',lambda r:f"{r['reduction']:.2f}"),
        ('Moved / equal cells',lambda r:f"{r['vs_uniform']:.2f}"),
        ('Moved / uniform finest',lambda r:f"{r['vs_finest']:.2f}"),
        ('FGMRES original → moved',lambda r:f"{r['fg_control']:.0f} → {r['fg_moved']:.0f}")])
    guard_section=''
    if guard:
        gr=[]
        for pos in ('center',)+POSITIONS:
            for grid in ('s32','s64'):
                gr.append(dict(pos=pos,grid=grid,**{m:number(guard,dict(position=pos,grid=grid,method=m),'L1')
                     for m in ('tangent_off','tangent_on','guarded')}))
        guard_section='<section><h2>界面方式の切替</h2><p>同じ実験用guard candidate binaryで接線補間off/onとguard付き法線二次を切り替えた。これは固定publication sourceとの混合比較ではない。各条件3反復、入力と閾値は一致。guard candidateの接線onは配置試験のcontrolとL1が最大1.7×10⁻²¹以内、FGMRES回数も一致した。接線補間をoffにするとface/cornerではL1が約17–34%増え、diagonalだけ約2–6%減るため、一律offは精度改善策にならない。guard付き法線二次は現行接線on比でL1をfaceで約34–41%、diagonalで約52–60%減らした。しかしdiagonal S64/128のguard誤差5.95×10⁻⁸は、現行方式で配置を移した3.73×10⁻⁸よりまだ大きい。既存のcoupled collapseの頑健性課題があるため、本合成問題のみでguardをproduction defaultにはしない。</p>'+embedded(out,'interface_modes_accuracy')+embedded(out,'interface_modes_iterations')+table(gr,[('Pulse',lambda r:r['pos']),('Grid',lambda r:r['grid']),('Tangential off L1',lambda r:f"{r['tangent_off']:.3e}"),('Tangential on L1',lambda r:f"{r['tangent_on']:.3e}"),('Guarded L1',lambda r:f"{r['guarded']:.3e}")])+'</section>'
    profile_section=''
    if profile:
        pr=[]
        for pos in ('center','diagonal'):
            for grid in ('s32','s64'):
                for mode in ('tangent_off','tangent_on','guarded'):
                    timing=[float(r['timer_no_output_wall_s_per_step']) for r in profile
                            if r['position']==pos and r['grid']==grid and r['mode']==mode
                            and r.get('error','')=='']
                    pr.append(dict(pos=pos,grid=grid,mode=mode,
                        t=median(timing),tmin=min(timing),tmax=max(timing),
                        f=number(profile,dict(position=pos,grid=grid,mode=mode),'fld_solve_wall_fraction'),
                        it=number(profile,dict(position=pos,grid=grid,mode=mode),'fgmres_per_all_step')))
        profile_section='<section><h2>120 step の測定</h2><p>5 stepのwarm-up後115 stepをPerformanceTimerで測定。開始前の初期化と最終HDF出力は区間外、各stepのhistory書き出しはtimerのoutput区分をrankごとに引いてから最大rank時間を採用した。FLD solve割合はその最遅rankのFLD時間を同rankのoutput控除後wallで割った値。棒と表は3回の中央値、ひげと括弧は実測範囲。instrumentationの追加負荷があるので、異なる計測方式の12 step総wallと混ぜない。</p>'+embedded(out,'profile_wall')+table(pr,[('Pulse',lambda r:r['pos']),('Grid',lambda r:r['grid']),('Mode',lambda r:r['mode']),('Wall s/step median [range]',lambda r:f"{r['t']:.4f} [{r['tmin']:.4f}, {r['tmax']:.4f}]"),('FLD solve fraction',lambda r:f"{r['f']:.2%}"),('FGMRES/step',lambda r:f"{r['it']:.2f}")])+'</section>'
    tuning_section=''
    if mg2 and tune:
        tr=[]
        for mode in ('tangent_on','guarded'):
            for label,source,variant in (('baseline',profile,None),('MG ×2',mg2,None),
                                         ('smooth 1+1',tune,'smooth11'),('cache',tune,'cache'),
                                         ('smooth+cache',tune,'smooth11_cache')):
                sample=[r for r in source if r['mode']==mode and r['position']=='diagonal'
                        and r['grid']=='s64' and (variant is None or r['variant']==variant)
                        and r.get('error','')=='']
                tr.append(dict(mode=mode,label=label,
                    wall=median(float(r['timer_no_output_wall_s_per_step']) for r in sample),
                    fg=median(float(r['fgmres_per_all_step']) for r in sample)))
        tuning_section='<section><h2>MG設定の対照試験</h2><p>斜め・元配置S64/128、120 step、各3反復で比較。すべてNewton/FGMRES収束、Er正、エネルギー保存を確認した。MG V-cycleを1→2回にするとFGMRES反復は減るがwallは増えた。pre/post平滑化を各1回にすると、この線形拡散問題では反復は増えてもwallは短くなる。cacheは今回の条件で利得が見られない。後者の広いFLD問題での頑健性は未検証であり、solver既定値を変更する根拠にはしない。baselineと各変種は同じ装置・計時法で測定したが別ジョブのため、数%の差はノードの時間変動を含み得る。</p>'+embedded(out,'mg_tuning_wall')+table(tr,[('Mode',lambda r:r['mode']),('Variant',lambda r:r['label']),('Wall s/step',lambda r:f"{r['wall']:.4f}"),('FGMRES/step',lambda r:f"{r['fg']:.2f}")])+'</section>'
    stability_section=''
    if stability:
        selected=[]
        for group,run in (('moved_diagnostic_runs','diagonal_s64_moved_original'),
                          ('moved_diagnostic_runs','diagonal_s64_moved_tangent_off'),
                          ('moved_diagnostic_runs','diagonal_s64_moved_guarded'),
                          ('placement_stability_runs','face_r1'),
                          ('placement_stability_runs','corner_r1'),
                          ('stability_runs','halfdt'),('stability_runs','flatD'),
                          ('coefficient_runs','flatD_corner'),
                          ('coefficient_runs','flatD_max'),
                          ('coefficient_runs','grad025'),
                          ('uniform_stability_runs','u64'),
                          ('uniform_stability_runs','u128'),
                          ('face_loop_moved_runs','diagonal_s64_moved_r1'),
                          ('coarse_stability_runs','diagonal_s32_moved'),
                          ('fixed_hydro_runs','diagonal_s64_moved'),
                          ('zero_radiation_pulse_diag_runs','diagonal_s64_moved'),
                          ('rk3_hydro_runs','diagonal_s64_moved')):
            selected.extend(r for r in stability if r['group']==group and r['run']==run)
        stability_section='<section><h2>破綻条件の切り分け</h2><p>下表はt=0.03までの長時間run。faceとcornerのmoved SMRは各3反復ともcycle 54、diagonalは接線on/off・guard付きのいずれもcycle 64で停止した。同じ変係数・Δtのuniform U64/U128、粗いSMR S32/64、Δt半分のS64/128は完走。<b>hydro/active=fixed</b>でρ(x)を固定すると、元の変係数・SMR・Δtのまま120 step完走した。一方、輻射pulseを消してEr(0)=1一定にしても、HDを進めれば同じcycle 64で停止した。さらに<b>RK2→RK3だけを変更した対照は同じdtで完走し、ρ変化は2.6×10⁻¹⁵、L1は密度固定と1.56×10⁻⁷で一致</b>した。したがってHD密度場の時間積分の不安定が発端であり、輻射pulseやFLD界面補間ではない。一定係数群はρも一様に変えているので、係数勾配だけを切り分けた対照ではない。振幅を0.5→0.25に減らすと密度コントラストも減り、停止がcycle 102に遅れた。face走査だけを高速化してもcycle64で停止する。固定dt=0.00025、finest Δx=1/128で初期の音速×dt/Δxは最大約0.51。半分のdt・RK3・一段粗いfinest格子が安定である事実から時間積分の影響は明瞭だが、一般的な安定閾値は本試験だけでは確定しない。</p>'+embedded(out,'stability_variants')+table(selected,[('Case',lambda r:r['run']),('Status',lambda r:'Er negative' if r['numerical_failure']=='True' else 'completed'),('Last cycle',lambda r:r['last_cycle']),('Last successful Er min',lambda r:r['last_snapshot_min_Er'])])+'</section>'
    loop_section=''
    if original8 and face8 and original16 and face16:
        lr=[]
        for label,before,after in (('16³',original16,face16),('8³',original8,face8)):
            def wall(data):
                vals=[float(r['timer_no_output_wall_s_per_step']) for r in data
                      if r['mode']=='control' and r.get('error','')=='']
                return median(vals)
            lr.append(dict(block=label,before=wall(before),after=wall(after)))
        loop_section='<section><h2>界面face走査の単独最適化</h2><p>元実験branchの<code>SyncInterfaceFaceMoments</code>はMeshBlockの全内部セル×6面を毎回走査するが、defaultの界面交換に必要なのはfaceに接するセルだけである。独立branch <code>4100526ee</code>で走査範囲のみ変更し、他の算法・閾値・入力はそのまま、同じcnb580の64 MPI rankで各3回測定した。120 stepの最終HDF <code>user_out_var</code>全値とFGMRES回数は、対応する元実行と一致した。内側ループの候補数は16³ blockで16分の1、8³ blockで8分の1。wallの減少は全計算の値であり、その比率より小さい。<b>これは実験branch上の性能改善候補で、publication solver/defaultへは未統合。</b> guard候補branchにある他の変更との速度差は、この単独変更へ帰していない。</p>'+embedded(out,'face_loop_isolation')+table(lr,[('MeshBlock',lambda r:r['block']),('Original s/step',lambda r:f"{r['before']:.4f}"),('Face-only s/step',lambda r:f"{r['after']:.4f}"),('Speedup',lambda r:f"{r['before']/r['after']:.2f}×")])+'</section>'
    fixed_section=''
    if fixed:
        fr=[]
        for grid in ('u64','s64','u128'):
            sample=[r for r in fixed if r['grid']==grid and r.get('error','')=='']
            if not sample:continue
            fr.append(dict(grid=grid,cells=int(sample[0]['active_cells']),
                L1=median(float(r['L1']) for r in sample),
                wall=median(float(r['wall_s_per_measured_step']) for r in sample),
                wallmin=min(float(r['wall_s_per_measured_step']) for r in sample),
                wallmax=max(float(r['wall_s_per_measured_step']) for r in sample),
                fg=median(float(r['fgmres_per_step']) for r in sample)))
        fixed_section='<section><h2>静止媒体として再評価したSMRの利点</h2><p><code>hydro/active=fixed</code>とした同一問題をS64/128、U64、U128でt=0.03まで3回ずつ実行。すべて同じソース・binary・64 MPI rank・ノード・Δt・solver閾値で、初期密度は全step不変。L1の参照は120回の解析的Fourier–Galerkin backward-Euler cell average。時間は5 step warm-up後の115 stepでoutput区間を除くrank最大のPerformanceTimer値。丸点は独立run、大きな中抜き円は中央値。</p>'+embedded(out,'fixed_hydro_error_cost')+table(fr,[('Grid',lambda r:r['grid']),('Active cells',lambda r:f"{r['cells']:,}"),('L1 at t=0.03',lambda r:f"{r['L1']:.3e}"),('Wall s/step median [range]',lambda r:f"{r['wall']:.4f} [{r['wallmin']:.4f}, {r['wallmax']:.4f}]"),('FGMRES/step',lambda r:f"{r['fg']:.2f}")])+'<p>S64/128は同じcoarse spacingのU64より誤差が3.56倍小さく、同じfinest spacingのU128とほぼ同じ誤差を4.27倍少ないactive cellsで得た。ただしwallの比較にはMeshBlock数・MPI負荷・粗細通信が含まれ、セル数の削減が同率の時間削減を保証しない。</p></section>'
    tradeoff_section=''
    if fixed:
        named=(('u64','Uniform U64'),('s64_center','SMR central, original'),
               ('s64','SMR moved, original'),('u128','Uniform U128'),
               ('opt_center','SMR central, face-only'),
               ('opt_moved','SMR moved, face-only'),('opt_u128','Uniform U128, face-only'))
        trade=[]
        for key,label in named:
            z=[r for r in fixed if r['grid']==key and not r.get('error')]
            if len(z)!=3:continue
            trade.append(dict(label=label,cells=int(z[0]['active_cells']),
                L1=median(float(r['L1']) for r in z),
                wall=median(float(r['wall_s_per_measured_step']) for r in z),
                lo=min(float(r['wall_s_per_measured_step']) for r in z),
                hi=max(float(r['wall_s_per_measured_step']) for r in z),
                fg=median(float(r['fgmres_per_step']) for r in z)))
        if len(trade)==7:
            tradeoff_section='<section><h2>同じ問題で配置・ブロック数・走査方法を比較</h2><p>静止媒体でt=0.03まで進めた21/21 runの結果。中央と移動のSMRはいずれも491,520 active cellsだが、中央は120個の16³ MeshBlocks、移動は960個の8³ MeshBlocksを使用する。移動したパッチは勾配をよく覆い、L1を3.58×10⁻⁷→1.56×10⁻⁷に下げる一方、block数と界面処理を増やす。<code>face-only</code>は独立branchの<code>SyncInterfaceFaceMoments</code>走査範囲のみの変更で、元版との最終HDF全datasetとFGMRES回数が各対応格子で一致した。表の時間は同じ専有ノード、64 MPI ranks、5 step warm-up後の115 step、I/O除外の3 run中央値と実測範囲。</p>'+embedded(out,'fixed_patch_tradeoff')+table(trade,[('Grid',lambda r:r['label']),('Active cells',lambda r:f"{r['cells']:,}"),('L1',lambda r:f"{r['L1']:.3e}"),('Wall s/step median [range]',lambda r:f"{r['wall']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]"),('FGMRES/step',lambda r:f"{r['fg']:.2f}")])+'<p>現行実験版では移動SMR 0.3841 s/step はU128 0.1802 s/stepの2.13倍で、セル数が少なくても速度上の利点はない。face限定走査で移動SMRは0.1919 s/stepへ約2.00倍改善するが、同条件のU128 0.1795 s/stepより約7%遅い。中央SMRはface限定後0.0948 s/stepと速いが、移動SMRよりL1が約2.29倍大きい。したがってこの実装・配置・64 rankでは<b>精度とactive cell数にはSMRの利点がある一方、同程度の精度を得るwall time上の優位は未確認</b>。FGMRESは中央SMR 8.0、移動SMR 6.67、U128 5.0回/stepで、反復と各回の界面・MeshBlock費用の両方が効く。用途一般の性能比ではない。</p></section>'
    memory_section=''
    if memory:
        mr=[]
        for key,label in (('u64','Uniform U64'),('s64_center','SMR central'),
                          ('s64','SMR moved'),('u128','Uniform U128')):
            v=[float(r['maxrss_mib'])/1024 for r in memory if r['grid']==key and r['state']=='COMPLETED']
            if v:mr.append(dict(label=label,n=len(v),med=median(v),lo=min(v),hi=max(v)))
        memory_section='<section><h2>メモリ利用の実測</h2><p>同じXDノードのSlurm <code>sacct</code> が記録したMPIジョブstepの<code>MaxRSS</code>。これは各rankのpeak RSSではなくstep単位の会計値であり、ランクごとのメモリ量として扱わない。原実験binaryのU128は6実行（タイマーなし3、タイマーあり3）、SMRは各3実行の中央値と実測範囲。出力/起動等を含むpeakであり、解の配列だけのサイズではない。</p>'+table(mr,[('Grid',lambda r:r['label']),('Runs',lambda r:str(r['n'])),('Step MaxRSS GiB median [range]',lambda r:f"{r['med']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]")])+'<p>移動SMRはU128の約85%、中央SMRは約69%のstep MaxRSS。active cellsは両SMRともU128の23.4%だが、MeshBlock、ghost、multigrid、通信・solver配列などの固定/界面費用があるため、メモリ削減はセル数比と一致しない。大規模runでメモリ上限を満たす利点はあるが、今回はper-rank peak RSSを直接測っていない。</p></section>'
    placement_guidance='<section><h2>細分化領域をどこに置くか</h2><p>Gaussian <code>g=A exp[-r²/(2σ²)]</code>では勾配の大きさは<code>|∇g|=A r exp[-r²/(2σ²)]/σ²</code>で<code>r=σ</code>に最大がある。一方、中心<code>r=0</code>で勾配はゼロでも曲率とLaplacianは大きく、3Dでは<code>∇²g(0)=-3A/σ²</code>。したがって山の中心を粗いまま残し、最大勾配だけを細いshellで囲む方法は、このGaussianに対して自明に有利ではない。中心が平坦なplateauを持つ別問題ならshellが有効な場合はあるが、本問題では未実測である。</p><p>配置基準は単一時刻の<code>|∇Er|</code>だけでなく、Erの曲率、<code>D(x)</code>の変化、粗格子と細格子の解の差、目的とする物理時間までの拡散による広がりを含める。粗細境界を大きな勾配・曲率の直上に置かず、山の斜面と有意な裾を細分化領域の内部に収める。周期境界をまたぐ裾も確認する。shell型の複数patchは内外両方に粗細界面を作り、MeshBlock数と通信/反復費用が増える可能性がある。候補配置はglobal L1と界面帯の寄与、active cells、step MaxRSS、wallを同時に比較して選ぶ。</p></section>'
    style='''<style>body{font-family:system-ui,sans-serif;max-width:1180px;margin:2em auto;line-height:1.58;color:#20232a}img{display:block;width:100%;height:auto;margin:1em 0;border:1px solid #ddd}table{border-collapse:collapse;font-size:.84em;width:100%;overflow:auto;display:block}th,td{border-bottom:1px solid #ddd;padding:.35em .5em;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}section{margin:2.2em 0}code{background:#eee;padding:1px 3px}</style>'''
    body=f'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>WOR-216 SMR誤差・収束時間の原因調査</title>{style}
<h1>WOR-216：固定SMRで誤差と収束時間が増える理由</h1><p>2026-12-18。既存の3D周期Gaussian拡散105 runを再解析し、refined cubeの配置48 run、界面補間90 run、長時間計時を追加した。<b>論文固定solver/defaultは変更していない。</b></p>
<section><h2>最初に読む結論</h2><p>中央の固定cubeに対しpulseをずらすと、強い勾配が粗格子または粗細境界に残る。元配置では面・粗格子側・斜め・角のSMR誤差の約48–91%が粗格子側に集中する。同じcell数のままcubeをpulseへ移すと、<b>t=0.003の短時間試験では</b>L1誤差は約2.5–4.7分の1になり、ほぼ同じactive cell数のuniformより小さい。斜め位置では粗側の界面帯誤差が同じ粗格子幅のuniformの約4.3倍（S32/64）／9.2倍（S64/128）であり、配置だけでなく界面付近の離散誤差も存在する。<b>移動したS64/128の面・角・斜め配置を長時間延長すると全て失敗したが、密度固定の対照は完走した。発端はradiation solverの収束ではなく、静止媒体を意図した試験で進めていたHD密度場の粗細境界付近の振動である。</b> 速度については、粗細界面face情報の全セル走査が大きな無駄であることを単独変更・同一解で確認した。</p></section>
<section><h2>何を計算したか</h2><p>周期箱[0,1]³、E<sub>r</sub>=1+0.05×周期Gaussian（幅σ=0.06）。初期密度をρ(x)=1/[1+0.5cos(2πx)]と置き、一定opacityから初期D(x)=0.06245676208333333[1+0.5cos(2πx)]を作った。固定flux limiterは1/3。matter–radiation exchangeとradiation forceはoffだが、<b>元の入力ではHDを通常通り進めていた</b>。速度初期値0、gas pressure一定100で、意図した連続解の媒体は静止する。Δt=0.00025×12、t=0.003。Newton/FGMRES閾値はいずれも10⁻¹⁰。参照解は密度静止を仮定した独立Fourier–Galerkin backward-Euler解を各セルで厳密に体積平均したもの。短時間のt=0.003では密度変化の最大は7.8×10⁻¹⁶で、この参照仮定は成立している。長時間にHDが乱れたrunではDも変化するため、同じ参照解を精度判定には使わない。</p>{embedded(out,'setup_patch_placement')}<p>Controlは[0.25,0.75]³、movedも体積1/8でactive cell数は同一。face/coarse/cornerの対照ペアは各120 MeshBlocks、diagonalは格子にcubeを合わせるため各960 MeshBlocks。したがって各ペア内の比較は整合するが、異なる位置のwall timeはブロック数の差を含む。粗格子側pulseでは周期境界をまたぐ裾をmoved cubeが覆い切れず、他の位置ほど改善しない。中心から最寄りの粗細境界までの距離は、movedの面・斜め・角で0.25=4.17σだが、粗格子側では周期境界を考慮すると0.125=2.08σにとどまる。この差が裾の残存を説明する。4σはこのGaussianの観測値であり、一般的なAMR閾値ではない。</p></section>
<section><h2>配置を変えた実測</h2><p>各条件3回の独立runの中央値。Uniform equal cellsはS32/64に対してU40、S64/128に対してU80で、cell数は近いが完全一致ではない。Uniform finestはそれぞれU64とU128で、SMRと同じ最細セル幅だがactive cellsは約4.27倍ある。L1は全領域の体積重み付き絶対誤差。FGMRESは12 stepの合計。配置改善でFGMRESも多くの条件では減るが、粗格子側S32/64では60→72と逆に増えた。精度改善と反復削減は同義ではない。</p>{embedded(out,'placement_accuracy')}{placement_table}{embedded(out,'placement_iterations')}</section>
<section><h2>誤差の位置</h2><p>界面帯はrefined cubeの面から粗格子2セル幅以内。粗・細側と界面帯内外の4区分に、各セルの|E<sub>r</sub>−参照|×体積を加算した。棒はglobal L1への寄与率であり、各領域の平均誤差ではない。斜め条件では元配置の粗側界面帯が大きく、movedではほぼ消える。粗格子側pulseでは周期境界をまたぐ裾が残り、movedでも粗側が約31–34%を占める。</p>{embedded(out,'placement_error_budget')}</section>
<section><h2>長時間延長で発見した異常</h2><p>斜めmoved S64/128をΔt=0.00025のまま延長すると、3/3 runがcycle 64、t=0.016でEr負値となり停止した。元配置controlは3/3 runが120 stepを完走した。接線補間offとguard付き法線二次でも同じcycle 64で停止した。<b>先に密度場が乱れた。</b> 最大|ρ−ρ(0)|はt=0.012で1.01×10⁻⁵、t=0.014で2.55×10⁻³、t=0.016で0.379。3種類のFLD界面方式で密度場はbitwise一致しており、接線補間の選択が発端ではない。Er最小0.8274、最大1.2085は後続の症状である。密度とErの振動はmoved cubeの下側の角(x,y,z)=(0.125,0.375,0.125)付近に集中する。失敗直前までNewtonと真のFGMRES残差は閾値内で、単なるsolver不収束ではない。保存性は正常なので全量の保存だけでは局所振動を見落とす。</p>{embedded(out,'density_precedes_radiation')}{embedded(out,'density_corner_three_planes')}{embedded(out,'instability_corner_three_planes')}<p>下図は接線補間on/off・guardの最終成功snapshot（t=0.016）。参照は密度が静止した場合の64 step解析的backward-Euler cell averageであり、密度が既に乱れたこの時刻では<b>誤差の厳密な参照解ではない</b>。振動位置を示す図として読む。</p>{embedded(out,'instability_corner_error')}</section>
{stability_section}{fixed_section}{tradeoff_section}{memory_section}{placement_guidance}{guard_section}{profile_section}{tuning_section}{loop_section}
<section><h2>原因と対処の範囲</h2><p>この問題が意図するのは静止した可変係数媒体の放射拡散であり、初期密度の空間変化はopacity×ρを通じてD(x)を作るためのものだった。元入力はHDも更新したため、固定Δtで粗細境界の角近傍に生じた微小な密度振動が各step約2倍で増幅され、後にDとErを乱した。短時間のt=0.003ではρは丸め誤差以内に保たれ、従来の精度比較は成立する。長時間の失敗はFLDの接線補間on/offやguard付き法線二次を切り替えても同じで、<b>FLD補間の優劣やNewton許容誤差をこの失敗から判断してはいけない</b>。放射のみを検証する場合は既存の<code>hydro/active=fixed</code>を使い、密度不変・Er正・保存性を確認する。HDを進める対照ではRK3または半分のdtが本問題を完走したが、実問題へ一般化する前にHD/SMRの角付近の摂動と安定時間刻みを別に検証する。初期状態のfinest-cell音速CFLは約0.51で、一般的な安全閾値はここから決めない。高速化のface限定走査は物理解の変更なしに時間を下げた一方、同じ不安定入力を救わない。</p></section>
<section><h2>文献と手法の位置付け</h2><p>Pernice &amp; Philipのimplicit AMR radiation diffusion研究は、界面で補間した値からfine face fluxを作り、coarse faceと一致させることに加え、強い係数変化の近くではrefinementの配置が精度を左右すると述べている。<a href="https://citeseerx.ist.psu.edu/document?doi=3c01cc7198bb8df72404a653e564d720dc16fa50&amp;repid=rep1&amp;type=pdf">原論文</a>。Feng et al. (2018)は線形/二次の粗細補間とflux balancingを比較している。<a href="https://doi.org/10.1016/j.jcp.2017.09.065">DOI</a>。既存WOR-216のstencil oracleは、接線だけを高次化しても法線方向二点勾配の局所flux誤差が残ることを示した。本試験のguarded法線二次はその候補であり、合成問題での改善がcollapseなど全用途のdefault採用を意味しない。</p></section>
<section><h2>健全性と再現性</h2><p>配置48/48 runと界面方式90/90 runは12/12 step収束、正値、全輻射エネルギー保存、初期cell-average一致、true linear residual&lt;10⁻¹⁰を確認。元105/105 runも同様に有効。配置試験の最大相対Er保存driftは2.45×10⁻¹⁵、界面方式は1.34×10⁻¹⁵。全3反復のL1は各条件でbitwise一致した。production solver、論文TeX、採用Figureは変更していない。配置試験binary SHA-256 <code>93424365c1e5df63ea2bfa68870041dfb163f6d7fd06c6c267faaad104be70a4</code>、検証pgen source commit <code>a959caa90a320c1327eab779f3da63eb8127a54c</code>。guard試験は独立candidate commit <code>303780399ac5baf6c068e41bd7dba8e1add9e74d</code>、src tree <code>09dd3259a75776575fa0dc82248d2216a114aa20</code>、ideal-gas binary SHA-256 <code>2916a4b30b81f65aa7f822d13b686fb71f04acaa0793b22c6201b764a1b0efc1</code>。face走査単独変更commit <code>4100526eeca5d9320cdcc3526aa2e0cb77d54bd6</code>、binary SHA-256 <code>46d029fdf3e1406be74e750d95956653afb904e5114bfb3ca036e83ab344bb6d</code>。いずれもdouble precision、MPI、<code>-O3 -std=c++11</code>。Input、Slurm script、rank log、HDF、binary/input hash、CSVは本reportの親directoryに保存。主なSlurm job IDは配置367036–37、guard367054–58、長時間profile367059–60、MG367061/367075、配置長時間367062/367083、安定性367074/367081/367084/367088/367089/367092/367093/367094/367100、face走査367085–87、静止媒体計時367095/367097/367101/367102。失敗した最初のguard buildはtable EoS設定の誤りで実計算が始まらず、<code>guard_runs/</code>へ隔離し、結果には含めない。ideal-gasで再buildしたrunは<code>guard_runs_v2/</code>に別保存。誤った<code>hydro/active=fixed</code>のnlim=1000を指定した2回の部分runは即中断し、<code>fixed_hydro_runs/*wrong_dt</code>と<code>fixed_central_runs/*wrong_dt</code>に隔離した。</p></section>
</html>'''
    (out/'report_ja.html').write_text(body)
    print(out/'report_ja.html')


if __name__=='__main__':main()
