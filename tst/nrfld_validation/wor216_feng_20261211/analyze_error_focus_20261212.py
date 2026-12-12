#!/usr/bin/env python3
"""Analyze saved outer-slab SMR controls against matched uniform references.

This is a numerical geometry experiment. The uniform N128 solution is a
numerical control; no analytic solution exists for the nonlinear limiter case.
"""
import base64
import csv
import importlib.util
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
out = here / 'results'
spec = importlib.util.spec_from_file_location('reference', here / 'analyze_highR_reference.py')
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
raw = Path('/home/kosuke/simulation/wor216_error_focus_20261212')
uniform = {
    'variable opacity': Path('/home/kosuke/simulation/wor216_highR_varcoeff10_20261212/uniform'),
    'constant opacity': Path('/home/kosuke/simulation/wor216_feng_runs_20261211/variable_limiter_highR_uniform'),
}
with (out / 'direct_face_main_20261212.csv').open() as stream:
    previous = list(csv.DictReader(stream))
rows = []
for problem, uniform_dir in uniform.items():
    r64 = ref.uniform_array(uniform_dir / 'n64', 64)
    r128 = ref.uniform_array(uniform_dir / 'n128', 128)
    prior_problem = 'varcoeff10' if problem == 'variable opacity' else 'constant'
    for method in ('current', 'cellavg_pi'):
        old = next(r for r in previous if r['problem'] == prior_problem
                   and r['method'] == method and r['post_schur_smooth'] == '0')
        rows.append(dict(problem=problem, placement='center', method=method,
                         L1_vs_N128=float(old['L1_vs_N128']),
                         L2_vs_N128=float(old['L2_vs_N128']),
                         Linf_vs_N128=float(old['Linf_vs_N128']),
                         L1_vs_Richardson=float(old['L1_vs_Richardson']),
                         min_Er=float(old['min_Er']), active_cells=451584,
                         meshblocks=882, Newton=int(old['newton_iterations']),
                         FGMRES=int(old['fgmres_iterations']),
                         max_true_linear_residual=float(old['max_true_linear_relative_residual']),
                         relative_Er_conservation=float(old['max_Er_relative_drift']),
                         wall_seconds_with_startup=float(old['wall_seconds_including_MPI_startup']),
                         provenance='saved matched run, job 363005'))
        directory = raw / (method if prior_problem == 'varcoeff10' else f'constant_{method}')
        assert (directory / 'status.txt').read_text().strip() == 'returncode=0'
        c = ref.compare(directory, r64, r128, method)
        path = sorted(directory.glob('*.fields.*.athdf'))[-1]
        with h5py.File(path) as h:
            levels = h['Levels'][:]
            assert len(levels) == 882 and set(levels) == {0, 1}
            cells = len(levels) * 512
        log = (directory / 'mpi-0.log').read_text()
        nr = [(s, int(n)) for s, n in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)', log)
              if s != 'dt_zero_initialization']
        fg = [(int(n), float(res)) for n, res in re.findall(
            r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)', log)]
        assert len(nr) == 12 and all(s == 'converged' for s, _ in nr)
        hist = np.loadtxt(next(directory.glob('*.hst')), comments='#')
        rows.append(dict(problem=problem, placement='outer', method=method,
                         L1_vs_N128=c['L1_vs_N128'], L2_vs_N128=c['L2_vs_N128'],
                         Linf_vs_N128=c['Linf_vs_N128'],
                         L1_vs_Richardson=c['L1_vs_Richardson'],
                         min_Er=c['min_Er'], active_cells=cells,
                         meshblocks=len(levels), Newton=sum(n for _, n in nr),
                         FGMRES=sum(n for n, _ in fg),
                         max_true_linear_residual=max(res for _, res in fg),
                         relative_Er_conservation=float(np.max(abs(hist[:,11]-hist[0,11]))/abs(hist[0,11])),
                         wall_seconds_with_startup=float(re.search(r'wall_seconds=([0-9.]+)',
                             (directory/'time.txt').read_text()).group(1)),
                         provenance='new XD job 363080' if prior_problem == 'varcoeff10' else 'new XD job 363086'))
    for n in (32, 64):
        c = ref.compare(uniform_dir / f'n{n}', r64, r128, f'uniform N{n}')
        rows.append(dict(problem=problem, placement=f'uniform N{n}', method='uniform',
                         L1_vs_N128=c['L1_vs_N128'], L2_vs_N128=c['L2_vs_N128'],
                         Linf_vs_N128=c['Linf_vs_N128'],
                         L1_vs_Richardson=c['L1_vs_Richardson'], min_Er=c['min_Er'],
                         active_cells=int(n*(n*7//4)**2), meshblocks=int((n//8)*(n*7//32)**2),
                         Newton='', FGMRES='', max_true_linear_residual='',
                         relative_Er_conservation='', wall_seconds_with_startup='',
                         provenance='saved uniform numerical control'))

# Independent, stronger coefficient-contrast control. Its amplitude, timestep,
# limiter, and physical end time differ from the 10x experiment; compare only
# placements within this group.
problem='100x fixed limiter'
uniform_dir=Path('/home/kosuke/simulation/wor216_feng_runs_20261211/variable_coeff100_uniform')
r64=ref.uniform_array(uniform_dir/'n64',64,final_time=.003)
r128=ref.uniform_array(uniform_dir/'n128',128,final_time=.003)
for placement in ('center','outer'):
    for method in ('current','cellavg_pi'):
        directory=raw/f'100x_{placement}_{method}'
        assert (directory/'status.txt').read_text().strip()=='returncode=0'
        c=ref.compare(directory,r64,r128,method,final_time=.003)
        with h5py.File(sorted(directory.glob('*.fields.*.athdf'))[-1]) as h:
            assert len(h['Levels'])==882 and set(h['Levels'][:])=={0,1}
        log=(directory/'mpi-0.log').read_text()
        nr=[(s,int(n)) for s,n in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)',log)
            if s!='dt_zero_initialization']
        fg=[(int(n),float(res)) for n,res in re.findall(
            r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)',log)]
        assert len(nr)==12 and all(s=='converged' for s,_ in nr)
        hist=np.loadtxt(next(directory.glob('*.hst')),comments='#')
        rows.append(dict(problem=problem,placement=placement,method=method,
                         L1_vs_N128=c['L1_vs_N128'],L2_vs_N128=c['L2_vs_N128'],
                         Linf_vs_N128=c['Linf_vs_N128'],L1_vs_Richardson=c['L1_vs_Richardson'],
                         min_Er=c['min_Er'],active_cells=451584,meshblocks=882,
                         Newton=sum(n for _,n in nr),FGMRES=sum(n for n,_ in fg),
                         max_true_linear_residual=max(res for _,res in fg),
                         relative_Er_conservation=float(np.max(abs(hist[:,11]-hist[0,11]))/abs(hist[0,11])),
                         wall_seconds_with_startup=float(re.search(r'wall_seconds=([0-9.]+)',
                             (directory/'time.txt').read_text()).group(1)),
                         provenance='new XD job 363090'))
for n in (32,64):
    c=ref.compare(uniform_dir/f'n{n}',r64,r128,f'uniform N{n}',final_time=.003)
    rows.append(dict(problem=problem,placement=f'uniform N{n}',method='uniform',
                     L1_vs_N128=c['L1_vs_N128'],L2_vs_N128=c['L2_vs_N128'],
                     Linf_vs_N128=c['Linf_vs_N128'],L1_vs_Richardson=c['L1_vs_Richardson'],
                     min_Er=c['min_Er'],active_cells=int(n*(n*7//4)**2),
                     meshblocks=int((n//8)*(n*7//32)**2),Newton='',FGMRES='',
                     max_true_linear_residual='',relative_Er_conservation='',
                     wall_seconds_with_startup='',provenance='saved uniform numerical control'))

with (out/'error_focus_comparison_20261212.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,rows[0].keys(),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,
                     'axes.titlesize':10,'legend.fontsize':8,'lines.linewidth':1.6,
                     'lines.markersize':5,'pdf.fonttype':42})
fig,axes=plt.subplots(1,3,figsize=(14.4,3.6),sharey=False)
for ax,problem in zip(axes,('constant opacity','variable opacity','100x fixed limiter')):
    subset=[r for r in rows if r['problem']==problem]
    values=[next(r['L1_vs_N128'] for r in subset if r['placement']==p and r['method']==m)
            for p,m in [('center','current'),('center','cellavg_pi'),
                        ('outer','current'),('outer','cellavg_pi'),
                        ('uniform N32','uniform'),('uniform N64','uniform')]]
    ax.bar(range(6),values,color=['#8a8a8a','#3e78af','#b5b5b5','#d17625','#dedede','#616161'])
    ax.set_xticks(range(6),['Center\ncurrent','Center\ncellavg Pi',
                             'Outer\ncurrent','Outer\ncellavg Pi','Uniform\nN32','Uniform\nN64'])
    ax.set(title=problem,ylabel='Volume-weighted $E_r$ $L_1$ vs uniform N128')
    ax.grid(axis='y',alpha=.2)
fig.tight_layout()
for ext in ('png','pdf'):
    fig.savefig(out/f'figure_error_focus_accuracy_20261212.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)

uniform32_dir=uniform['variable opacity']/'n32'
with h5py.File(sorted(uniform32_dir.glob('*.fields.*.athdf'))[-1]) as h:
    sigma=np.zeros(32); abs_error=np.zeros(32); count=np.zeros(32)
    r128=ref.uniform_array(uniform['variable opacity']/'n128',128)
    for b in range(len(h['Levels'])):
        x0=round(float(h['x1f'][b,0])*32)
        er=np.asarray(h['user_out_var'][0,b])
        target=ref.average_to_block(r128,128,h,b)
        for i in range(8):
            sigma[x0+i]+=float(np.sum(h['user_out_var'][2,b,:,:,i]))
            abs_error[x0+i]+=float(np.sum(np.abs(er[:,:,i]-target[:,:,i])))
            count[x0+i]+=64
    sigma/=count;abs_error/=count
profiles={'uniform N32':abs_error}
for label,directory in (('center cellavg Pi',Path('/home/kosuke/simulation/wor216_highR_varcoeff10_20261212/main/cellavg_pi')),
                        ('outer cellavg Pi',raw/'cellavg_pi')):
    integral=np.zeros(32)
    with h5py.File(sorted(directory.glob('*.fields.*.athdf'))[-1]) as h:
        for b in range(len(h['Levels'])):
            er=np.asarray(h['user_out_var'][0,b])
            target=ref.average_to_block(r128,128,h,b)
            xcenters=.5*(h['x1f'][b,1:]+h['x1f'][b,:-1])
            dx=np.diff(h['x1f'][b])[0]
            dy=np.diff(h['x2f'][b])[0]
            dz=np.diff(h['x3f'][b])[0]
            for i,xv in enumerate(xcenters):
                integral[min(31,int(xv*32))]+=float(np.abs(er[:,:,i]-target[:,:,i]).sum()*dx*dy*dz)
    profiles[label]=integral/(1.75**2/32)
with (out/'error_focus_uniform32_xprofile_20261212.csv').open('w',newline='') as stream:
    writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(('x','mean_sigma_R','uniform_N32_abs_error','center_cellavg_pi_abs_error','outer_cellavg_pi_abs_error'))
    writer.writerows(zip((np.arange(32)+.5)/32,sigma,profiles['uniform N32'],
                         profiles['center cellavg Pi'],profiles['outer cellavg Pi']))
fig,ax=plt.subplots(figsize=(7.1,3.8))
x=(np.arange(32)+.5)/32
for label,color,ls in [('uniform N32','#777777',':'),('center cellavg Pi','#3e78af','-'),
                       ('outer cellavg Pi','#d17625','-')]:
    ax.plot(x,profiles[label],color=color,ls=ls,label=label)
ax.set(xlabel='x',ylabel='Mean absolute $E_r$ error vs uniform N128')
ax2=ax.twinx();ax2.plot(x,sigma,color='#365f92',ls='--',label='$\\sigma_R$')
ax2.set_ylabel('Mean Rosseland extinction $\\sigma_R$')
ax.axvline(.25,color='0.5',ls=':',lw=1);ax.axvline(.75,color='0.5',ls=':',lw=1)
ax.grid(alpha=.2)
lines=ax.get_lines()[:3]+ax2.get_lines()
ax.legend(lines,[l.get_label() for l in lines],loc='upper center',fontsize=8)
fig.tight_layout()
for ext in ('png','pdf'):
    fig.savefig(out/f'figure_error_focus_coefficient_20261212.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)

with (out/'highR_varcoeff10_error_blocks_20261212.csv').open() as stream:
    blockrows=list(csv.DictReader(stream))
fig,ax=plt.subplots(figsize=(6.8,3.7))
for case,label,color,marker in [('current_smr','Center, current','#888888','o'),
                                ('cellavg_pi_smr','Center, cellavg Pi','#3e78af','s'),
                                ('outer_current_smr','Outer, current','#b5b5b5','^'),
                                ('outer_cellavg_pi_smr','Outer, cellavg Pi','#d17625','D'),
                                ('uniform_N64','Uniform N64','#303030','x')]:
    vals=np.array([sum(float(r['abs_error_integral']) for r in blockrows
                       if r['case']==case and int(r['root_block_x'])==x)/(.25*1.75**2)
                   for x in range(4)])
    ax.plot((np.arange(4)+.5)*.25,vals,marker=marker,label=label,color=color)
ax.axvline(.25,color='0.5',ls=':',lw=1);ax.axvline(.75,color='0.5',ls=':',lw=1)
ax.set(xlabel='x (center of each 0.25-wide root slab)',
       ylabel='Mean absolute $E_r$ error in slab',yscale='log')
ax.set_xticks([.125,.375,.625,.875]);ax.grid(alpha=.25);ax.legend(ncol=2)
fig.tight_layout()
for ext in ('png','pdf'):
    fig.savefig(out/f'figure_error_focus_spatial_20261212.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)

def img(name):
    return 'data:image/png;base64,'+base64.b64encode((out/name).read_bytes()).decode()
v=[r for r in rows if r['problem']=='variable opacity']
center=next(r for r in v if r['placement']=='center' and r['method']=='cellavg_pi')
outer=next(r for r in v if r['placement']=='outer' and r['method']=='cellavg_pi')
v100=[r for r in rows if r['problem']=='100x fixed limiter']
center100=next(r for r in v100 if r['placement']=='center' and r['method']=='cellavg_pi')
outer100=next(r for r in v100 if r['placement']=='outer' and r['method']=='cellavg_pi')
with (out/'error_focus_n64_comparison_20261212.csv').open() as stream:
    n64rows=list(csv.DictReader(stream))
n64table=''.join('<tr>'+''.join(f'<td>{r[k]}</td>' for k in
                    ('placement','method','L1_vs_N128','L2_vs_N128','Linf_vs_N128','FGMRES'))+'</tr>'
                for r in n64rows)
cells=outer['active_cells']
table=''.join('<tr>'+''.join(f'<td>{r[k]:.4e}</td>' if isinstance(r[k],float) else f'<td>{r[k]}</td>'
    for k in ('problem','placement','method','L1_vs_N128','L2_vs_N128','Linf_vs_N128',
              'active_cells','Newton','FGMRES'))+'</tr>' for r in rows)
html=f'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>WOR-216 誤差寄与と格子配置</title>
<style>body{{font:16px/1.65 sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#222}}
img{{max-width:100%}}table{{border-collapse:collapse;font-size:13px}}td,th{{padding:5px 8px;border:1px solid #bbb}}
code{{background:#eee;padding:2px 4px}}.note{{background:#edf3f8;padding:1em}}</style>
<h1>WOR-216: 誤差を最も効率よく減らす場所はどこか</h1>
<p>2026-12-12。既存の3次元非線形FLD検証を再解析し、同じ物理条件・セル数で固定SMRの位置だけを移した。これは実験branchの比較であり、publication solverの変更ではない。</p>
<h2>結論</h2><div class="note"><p>10倍変動opacityでは、中央を細分化した最良法のglobal L1の95.9%が未細分化の外側半領域から来た。同じ{cells:,} active cellsで細分化を外側へ移すと、L1は {center['L1_vs_N128']:.4e} → {outer['L1_vs_N128']:.4e}、{center['L1_vs_N128']/outer['L1_vs_N128']:.2f}倍小さくなった。参照はuniform N128数値解であり、厳密解ではない。</p></div>
<h2>計算設定</h2><p>3次元周期箱 [0,1]×[0,1.75]²、root 32×56×56、MeshBlock 8³、1段の固定細分化。中央配置は 0.25≤x≤0.75、外側配置は 0≤x≤0.25 と 0.75≤x≤1。両者ともroot blockの半数を細分化し882 MeshBlocks、451,584 active cells。初期 Er=1+0.5 cos[2π(x+y/1.75+z/1.75)]。10倍のsmooth opacity変化は中央に固定したまま。変数LP flux limiter、radiation only、固定dt=2.5×10⁻⁸、12 steps、t=3×10⁻⁷。Newton/FGMRES tolerance 10⁻¹⁰、MG pre/post 2/2。比較用に実験設定 post_schur_smooth=0 を全方式で統一した。</p>
<p>初期Erのcell averageはuniform N128に機械精度で一致。低opacityの外側では拡散係数が大きく、uniform N32自体の誤差が主に外側に分布する。これは原因の強い手掛かりだが、局所切断誤差の項別分解ではない。</p>
<p>保存済み初期Rosseland extinctionをuniform N128からの保守平均と比較すると、global L1は中央配置0.01349139、外側配置0.01349290で約0.011%の差。Erの65%改善は係数場の<strong>全体</strong>の表現誤差が下がっただけでは説明できない。遷移帯での局所的な係数誤差とface operatorの相互作用は未分離。</p>
<h2>Figure 1: 誤差とセル予算</h2><img src="{img('figure_error_focus_accuracy_20261212.png')}"><p>中央と外側で同じセル数。左からconstant opacity、10倍変動opacity、100倍変動opacity。Uniform N32/N64は参照として表示し、SMRの粗いセル幅はN32、細かいセル幅はN64。全方式を各問題のuniform N128解へ保守平均して比較した。100倍は振幅・dt・limiterが異なるため、10倍との絶対誤差を直接比較しない。</p>
<h2>Figure 2: 誤差の場所</h2><img src="{img('figure_error_focus_spatial_20261212.png')}"><p>各x-root slab（幅0.25）での体積平均絶対誤差。縦点線が固定SMR界面。中央配置では外側の粗い領域、特に物質係数の遷移のすぐ外側に誤差が残る。外側配置では誤差が下がり、残差は内側の粗い領域と界面にも残る。</p>
<h2>Figure 3: 係数と粗格子誤差</h2><img src="{img('figure_error_focus_coefficient_20261212.png')}"><p>最終Erの絶対誤差を幅1/32のx-binで平均し、保存済みRosseland extinctionと重ねた。uniform N32の全誤差の76.2%は、係数遷移のすぐ外側、合計25%体積の帯にある。外側細分化がこの帯を直接解像する。相関だけで個別の切断誤差項を特定したものではない。</p>
<h2>100倍contrastの独立対照</h2><p>既存WOR-216の固定λ=1/3、Er振幅0.05、dt=2.5×10⁻⁴、t=0.003を使用。center currentのL1は過去の6.700385×10⁻⁶と再現した。cellavg Piでは中央 {center100['L1_vs_N128']:.4e} → 外側 {outer100['L1_vs_N128']:.4e}（{center100['L1_vs_N128']/outer100['L1_vs_N128']:.2f}倍低下）。ここでも配置が補間方式より支配的。outer cellavg PiはFGMRES総反復24→36で、反復コストは増えた。</p>
<h2>定量結果</h2><table><tr><th>opacity</th><th>配置</th><th>方式</th><th>L1</th><th>L2</th><th>L∞</th><th>active cells</th><th>Newton</th><th>FGMRES</th></tr>{table}</table>
<h2>root N64での同セル数6条件</h2><p>root 64×112×112、finest N128、各配置とも3,612,672 active cells・7056 MeshBlocks。物理状態、dt、終了時刻、solverは10倍変動opacity試験と同じ。中央[0.25,0.75]、外側[0,0.25]∪[0.75,1]、遷移両側[0.125,0.375]∪[0.625,0.875]を比較。後者は粗細界面が4か所、前2者は2か所。</p>
<img src="{img('figure_error_focus_n64_20261212.png')}"><p>左がglobal L1、右が12ステップのFGMRES総反復。外側＋cellavg Piが最小の1.397×10⁻⁶。遷移両側＋cellavg Piは2.211×10⁻⁶で1.58倍大きく、FGMRESは60→72回。一定のセル数なら遷移の両側を覆うだけでは最適にならなかった。</p>
<img src="{img('figure_error_focus_n64_spatial_20261212.png')}"><p>幅1/64のx-binで平均したErの絶対誤差（対uniform N128）。灰色の点線がx=0.25,0.75、緑の点線が遷移両側配置で新たに作るx=0.125,0.375,0.625,0.875の粗細界面。新しい界面近くにも誤差の山ができる。低opacityの外側の大半を細かくし、界面を2か所に保つ配置がこの時刻では有利だった。細かい領域での機械精度付近の差は、uniform N128と同じcell幅を使っているため。</p>
<table><tr><th>配置</th><th>方式</th><th>L1</th><th>L2</th><th>L∞</th><th>FGMRES</th></tr>{n64table}</table>
<p>新規計算は全runが12/12 stepで収束し、retryなし、Erは正、最大true linear relative residual &lt;10⁻¹⁰、総Er保存誤差は数×10⁻¹⁴以下。root N32は1ノード共有、root N64は4ノード専有であり、どちらも各条件1回のwall timeから厳密な性能比は主張しない。MG/solver反復数は方式・配置で変わるのでCSVを参照。</p>
<h2>読み方と限界</h2><p>既存の細分化位置がこの試験の誤差分布に合っていなかった。補間法の改善も有効だが、ここでは格子の置き方がより大きく効いた。ただし外側配置の誤差はuniform N64より大きい。これは全域を細かくした計算との比較で、同じセル数ではない。結果は1つのsmooth oblique mode、1つの物理時刻に限定される。動的AMR、shock、collapseへの一般化やproduction default変更は未検証。</p>
<h2>再現性</h2><p>XD jobs 363078（1-step pilot）、363080（10倍変動opacity）、363086（一定opacity）、363090（100倍変動opacity）、363107（N64 pilot）、363108（N64本計算）。binary SHA256 71df15ccd5c2c5a0e3bac78ee8968fdd14a01e5450f8411383bc3433a38dfb22。実験source parent commit df5d769523f3a7bec7fb0005f0f6adb859214b48、src tree bbd3938f223fecc9cb753dbf1e96811da6bb7589。publication source 54494e9eとは別。rawの初期・最終HDF、全MPI rankログ、input/hash: /home/kosuke/simulation/wor216_error_focus_20261212/ 。元のXD runは /work/mizutaniks/wor216_feng_lambda_20261211/error_focus_n64_*_20261212/ 。解析コード: analyze_error_focus_20261212.py、analyze_error_focus_n64_20261212.py、diagnose_error_budget_20261212.py、diagnose_coefficient_sampling_20261212.py。数値CSV: error_focus_comparison_20261212.csv、error_focus_n64_comparison_20261212.csv、error_focus_n64_xprofile_20261212.csv、highR_varcoeff10_error_blocks_20261212.csv、error_focus_uniform32_xprofile_20261212.csv、error_focus_coefficient_sampling_20261212.csv。</p>
<h2>次の検証</h2><p>一つのstep・時刻だけで最適配置とは決めない。複数時刻で誤差が移動するか、保存済み非線形thermal-wave/checkpointで同じ傾向があるかを確認する。FLDが強く非線形で係数変化が急な箇所では、単純なEr勾配よりも局所残差・二格子差・flux差に基づくrefinement indicatorを検討する。</p>
</html>'''
(out/'error_focus_report_ja_20261212.html').write_text(html)
for r in rows:
    print(r['problem'],r['placement'],r['method'],r['L1_vs_N128'],r['Newton'],r['FGMRES'])
