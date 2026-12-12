#!/usr/bin/env python3
"""Self-contained Japanese report and publication-style discussion figures."""
import base64, csv, html, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nrfld_validation.io import read_athdf
from narechania_reference import STATES,RHO,C0,BN,K,modes,PUBLISHED

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/kosuke/simulation/wor214_narechania_runs_20261211')
PALETTE={'strong_fast':'#0072B2','strong_slow':'#D55E00',
         'weak_fast':'#009E73','weak_slow':'#CC79A7','alfven':'#555555'}
DT_CAPS={64:.002,128:.001,256:.0005,512:.00025}
RESOLUTIONS=(64,128,256,512)
plt.rcParams.update({'font.family':'Liberation Serif','font.size':12,
                     'axes.labelsize':13,'axes.titlesize':13,'axes.linewidth':1.0,
                     'xtick.labelsize':11,'ytick.labelsize':11,
                     'lines.linewidth':2.0,'lines.markersize':5,
                     'legend.fontsize':10.5,'pdf.fonttype':42,'ps.fonttype':42,
                     'savefig.dpi':180})
rows=list(csv.DictReader((HERE/'wave_summary.csv').open()))
roots=list(csv.DictReader((HERE/'table23_reproduction.csv').open()))
run_manifest=json.loads((HERE/'run_manifest.json').read_text())
images={}

def save(name,fig):
    fig.savefig(HERE/f'{name}.png',bbox_inches='tight')
    fig.savefig(HERE/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)
    images[name]=base64.b64encode((HERE/f'{name}.png').read_bytes()).decode()

def find(case,mode,n,amp=1e-5,dt=None):
    vals=[r for r in rows if r['case']==case and r['mode']==mode
          and int(r['nx'])==n and abs(float(r['amplitude'])-amp)<1e-12]
    if dt is not None:vals=[r for r in vals if abs(float(r['dt_cap'])-dt)<1e-10]
    return vals[0] if vals else None

def timeseries(row):
    d=ROOT/f"{row['case']}_{row['mode']}_n{row['nx']}_a{float(row['amplitude']):g}_dt{float(row['dt_cap']):g}"
    return d,list(csv.DictReader((d/'fourier_timeseries.csv').open()))

def fig(tag,caption):
    return f'<figure><img src="data:image/png;base64,{images[tag]}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'

def video(tag,caption,poster):
    encoded=base64.b64encode((HERE/f'{tag}.mp4').read_bytes()).decode()
    return (f'<figure><video controls playsinline preload="metadata" '
            f'poster="data:image/png;base64,{poster}">'
            f'<source src="data:video/mp4;base64,{encoded}" type="video/mp4">'
            f'動画を再生できない場合はMP4ファイルを直接開いてください。'
            f'</video><figcaption>{html.escape(caption)}</figcaption></figure>')

# 1. Published 8-root structure, using a symmetric log damping axis.
f,axs=plt.subplots(1,2,figsize=(11.5,4.2),layout='constrained')
for ax,case in zip(axs,('weak','strong')):
    rr=[r for r in roots if r['case']==case]
    for mode,color in [('fast','#0072B2'),('slow','#D55E00'),('alfven','#555555'),
                       ('thermal','#CC79A7'),('diffusion','#009E73')]:
        points=[r for r in rr if r['mode']==mode or r['mode']=='negative_'+mode]
        ax.scatter([float(r['omega_re']) for r in points],
                   [max(-float(r['omega_im']),1e-11) for r in points],
                   s=60,color=color,label=mode,zorder=3)
    ax.set_yscale('log');ax.set_xlabel(r'Re $\omega$ [s$^{-1}$]')
    ax.set_ylabel(r'$-\mathrm{Im}\,\omega$ [s$^{-1}$]')
    ax.set_title(case.capitalize()+' radiation');ax.grid(alpha=.18,which='both')
axs[1].legend(frameon=False,loc='upper left',bbox_to_anchor=(1.01,1))
save('figure_1_eigenvalues',f)

# 2. Four decay curves, with the analytic pure-mode exponential.
f,axs=plt.subplots(2,2,figsize=(11.4,7.5),layout='constrained')
for ax,(case,mode) in zip(axs.flat,[('weak','fast'),('weak','slow'),('strong','fast'),('strong','slow')]):
    p,E=STATES[case];_,w,_,ids=modes(p,E);s=w[ids[mode]]
    min_amplitude=1.0
    for n,ls in [(64,'o'),(128,'s'),(256,'^'),(512,'D')]:
        r=find(case,mode,n,dt=DT_CAPS[n])
        if r is None:continue
        _,ts=timeseries(r);x=np.array([float(v['time_code']) for v in ts])/json.loads((ROOT/f"{case}_{mode}_n{n}_a1e-05_dt{float(r['dt_cap']):g}"/'setup.json').read_text())['period_code']
        y=np.array([float(v['mode_amplitude']) for v in ts]);relative=y/y[0]
        min_amplitude=min(min_amplitude,float(relative.min()))
        ax.plot(x,relative,ls,linestyle='none',markevery=max(1,len(x)//12),label=f'N={n}')
    xline=np.linspace(0,1,250);period=2*np.pi/(-s.imag)
    theory=np.exp(s.real*period*xline)
    min_amplitude=min(min_amplitude,float(theory.min()))
    ax.plot(xline,theory,'k-',lw=2.3,label='linear theory')
    ax.set_yscale('log')
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(min_amplitude*.98,1.02)
    ticks=np.geomspace(min_amplitude*.98,1.0,4)
    ax.set_yticks(ticks,[f'{tick:.4g}' for tick in ticks])
    ax.set(xlabel='time / wave period',ylabel='Fourier amplitude / initial',title=f'{case.capitalize()} radiation · {mode}')
    ax.grid(alpha=.18);ax.legend(frameon=False,ncol=2)
save('figure_2_decay',f)

# 3. Damping and phase-speed convergence plus the fixed-N timestep experiment.
f,axs=plt.subplots(1,3,figsize=(15.2,4.4),layout='constrained')
for case,mode in [('weak','fast'),('weak','slow'),('strong','fast'),('strong','slow')]:
    vals=[find(case,mode,n,dt=DT_CAPS[n]) for n in RESOLUTIONS]
    vals=[v for v in vals if v]
    axs[0].plot([int(v['nx']) for v in vals],[100*float(v['gamma_relative_error']) for v in vals],
                'o-',color=PALETTE[f'{case}_{mode}'],label=f'{case} {mode}')
    axs[1].plot([int(v['nx']) for v in vals],[100*abs(float(v['phase_speed_relative_error'])) for v in vals],
                'o-',color=PALETTE[f'{case}_{mode}'],label=f'{case} {mode}')
guide_n=np.asarray(RESOLUTIONS,dtype=float)
axs[0].plot(guide_n,18*(guide_n/64)**-1,'--',color='#59636d',lw=1.5,
            label=r'$N^{-1}$ guide',zorder=1)
axs[1].plot(guide_n,.14*(guide_n/64)**-1,'--',color='#59636d',lw=1.5,
            label=r'$N^{-1}$ guide',zorder=1)
axs[1].plot(guide_n,.025*(guide_n/64)**-2,':',color='#59636d',lw=1.8,
            label=r'$N^{-2}$ guide',zorder=1)
axs[0].set_xscale('log',base=2)
axs[0].set_yscale('log')
axs[0].set(xlabel='cells per wavelength',ylabel='damping-rate excess [%]',xlim=(55,580))
axs[0].set_xticks(RESOLUTIONS,[str(n) for n in RESOLUTIONS]);axs[0].legend(frameon=False,fontsize=10);axs[0].grid(alpha=.18,which='both')
axs[1].set_xscale('log',base=2)
axs[1].set_yscale('log')
axs[1].set(xlabel='cells per wavelength',ylabel='absolute phase-speed error [%]',xlim=(55,580))
axs[1].set_xticks(RESOLUTIONS,[str(n) for n in RESOLUTIONS]);axs[1].grid(alpha=.18,which='both')
axs[1].legend(frameon=False,fontsize=10)
for n,dts,color in [(64,(.002,.00075),'#D55E00'),
                    (512,(.00025,.00008),'#0072B2')]:
    vals=[find('strong','fast',n,dt=d) for d in dts]
    steps=[json.loads((timeseries(v)[0]/'setup.json').read_text())['period_code']/int(v['cycles'])
           for v in vals]
    axs[2].plot(steps,[100*float(v['gamma_relative_error']) for v in vals],
                'o-',color=color,label=f'N={n}')
axs[2].set_xscale('log')
axs[2].set_yscale('log')
axs[2].set(xlabel='mean timestep [code time]',ylabel='damping-rate excess [%]',
           title='Strong fast · fixed N controls')
axs[2].grid(alpha=.18);axs[2].legend(frameon=False)
save('figure_3_convergence',f)

# 4. Phase residual relative to each physical eigenvalue.
f,axs=plt.subplots(2,2,figsize=(11.4,7.5),layout='constrained')
for ax,(case,mode) in zip(axs.flat,[('weak','fast'),('weak','slow'),('strong','fast'),('strong','slow')]):
    for n,mark in [(64,'o'),(128,'s'),(256,'^'),(512,'D')]:
        r=find(case,mode,n,dt=DT_CAPS[n])
        if not r:continue
        d,ts=timeseries(r);setup=json.loads((d/'setup.json').read_text())
        x=np.array([float(v['time_code']) for v in ts])/setup['period_code']
        y=np.unwrap([float(v['mode_phase_rad']) for v in ts])+2*np.pi*x
        ax.plot(x,y,marker=mark,markevery=max(1,len(x)//11),label=f'N={n}')
    ax.axhline(0,color='black',lw=.9)
    ax.set(xlabel='time / wave period',ylabel='phase minus theory [rad]',title=f'{case.capitalize()} radiation · {mode}')
    ax.grid(alpha=.18);ax.legend(frameon=False)
save('figure_4_phase',f)

# 5. Four six-field spatial profiles, each compared with the exact pure-mode wave.
spatial_figs=[]
for case,mode in [('weak','fast'),('weak','slow'),('strong','fast'),('strong','slow')]:
    r=find(case,mode,128,dt=.001);d,ts=timeseries(r)
    files=sorted(d.glob('narechania_wave.prim.*.athdf'))
    initial=read_athdf(files[0]);final=read_athdf(files[-1]);x=np.asarray(final['x1v']);t=float(final['Time'])
    setup=json.loads((d/'setup.json').read_text());s=complex(*setup['physical_eigenvalue_s'])*setup['time_unit_s']
    p,E=STATES[case]
    names=[('rho',1,r'$\delta\rho/\rho_0$'),('vel1',np.sqrt(p/RHO)/C0,r'$\delta v_x/(10^6\,\mathrm{cm\,s^{-1}})$'),
           ('vel2',np.sqrt(p/RHO)/C0,r'$\delta v_{\perp}/(10^6\,\mathrm{cm\,s^{-1}})$'),
           ('Bcc2',np.sqrt(p)/BN,r'$\delta B_{\perp}/B_0$'),('press',1,r'$\delta p/p_0$'),('Er',p/E,r'$\delta E/E_0$')]
    f,axs=plt.subplots(2,3,figsize=(12.2,7.1),layout='constrained')
    for ax,(name,scale,label) in zip(axs.flat,names):
        yi=np.asarray(initial[name]).mean(axis=(0,1))*scale
        yf=np.asarray(final[name]).mean(axis=(0,1))*scale
        a0=2*np.mean((yi-yi.mean())*np.exp(-2j*np.pi*x))
        ref=np.real(a0*np.exp(s*t)*np.exp(2j*np.pi*x))
        ax.plot(x,(yi-yi.mean())/1e-5,'--',lw=1.8,color='#858b93',
                label='initial wave',zorder=1)
        ax.plot(x,ref/1e-5,'k-',lw=2,label='linear theory after one period',zorder=2)
        ax.plot(x,(yf-yf.mean())/1e-5,'o',ms=4,markevery=4,
                color=PALETTE[f'{case}_{mode}'],label='Athena++ N=128',zorder=3)
        ax.set(xlabel=r'$x/\lambda$',ylabel=label+r' / $10^{-5}$');ax.grid(alpha=.18)
    axs.flat[0].legend(frameon=True,facecolor='white',framealpha=.9,
                       edgecolor='none',fontsize=9,loc='lower left')
    f.suptitle(f'{case.capitalize()} radiation · {mode} · one wave period',fontsize=16)
    tag=f'figure_5_{case}_{mode}_profiles';save(tag,f);spatial_figs.append((tag,case,mode))

# 6. Alfvén control: final amplitude and relative phase errors versus resolution.
f,axs=plt.subplots(1,2,figsize=(11.4,4.2),layout='constrained')
alfven_amplitude=[];alfven_phase=[]
for n in RESOLUTIONS:
    r=find('weak','alfven',n,dt=DT_CAPS[n])
    if r is None:continue
    d,ts=timeseries(r)
    setup=json.loads((d/'setup.json').read_text());x=np.array([float(v['time_code']) for v in ts])/setup['period_code']
    a=np.array([float(v['mode_amplitude']) for v in ts]);phase=np.unwrap([float(v['mode_phase_rad']) for v in ts])
    assert abs(x[-1]-1)<1e-8
    alfven_amplitude.append(abs(a[-1]/a[0]-1.0))
    alfven_phase.append(abs(phase[-1]+2*np.pi*x[-1])/(2*np.pi*x[-1]))
for ax,values,slope,ylabel in [
    (axs[0],alfven_amplitude,3,r'$|A(T)/A(0)-1|$'),
    (axs[1],alfven_phase,2,r'$|\phi_{\rm num}(T)-\phi_{\rm ref}(T)|/2\pi$')]:
    ax.plot(RESOLUTIONS,values,'o-',color='#0072B2',label='Athena++')
    ax.plot(RESOLUTIONS,[values[0]*(n/RESOLUTIONS[0])**(-slope) for n in RESOLUTIONS],
            '--',color='#6c7279',lw=1.5,label=rf'$N^{{-{slope}}}$ guide')
    ax.set_xscale('log',base=2);ax.set_yscale('log')
    ax.set_xticks(RESOLUTIONS,[str(n) for n in RESOLUTIONS])
    ax.set(xlabel='cells per wavelength',ylabel=ylabel,xlim=(55,580))
    ax.grid(alpha=.18,which='both');ax.legend(frameon=False)
save('figure_6_alfven',f)
for name in ('paper_wave_verification','paper_wave_alfven_control',
             'paper_wave_timestep_control'):
    images[name]=base64.b64encode((HERE/f'{name}.png').read_bytes()).decode()

root_table=''.join(f'<tr><td>{r["case"]}</td><td>{r["mode"]}</td><td>{float(r["omega_re"]):+.8e}</td><td>{float(r["omega_im"]):+.8e}</td><td>{float(r["paper_re"]):+.6e}</td><td>{float(r["paper_im"]):+.6e}</td></tr>' for r in roots)
main=[find(c,m,n,dt=DT_CAPS[n]) for c,m in [('weak','fast'),('weak','slow'),('strong','fast'),('strong','slow')] for n in RESOLUTIONS]
main=[r for r in main if r]
summary_table=''.join(f'<tr><td>{r["case"]} {r["mode"]}</td><td>{r["nx"]}</td><td>{float(r["phase_speed_theory_cm_s"]):.7e}</td><td>{float(r["phase_speed_fit_cm_s"]):.7e}</td><td>{100*float(r["phase_speed_relative_error"]):+.3f}%</td><td>{float(r["gamma_theory_s"]):.7e}</td><td>{float(r["gamma_fit_s"]):.7e}</td><td>{100*float(r["gamma_relative_error"]):+.2f}%</td></tr>' for r in main)
strong_fast_errors=' / '.join(f'{100*float(find("strong","fast",n,dt=DT_CAPS[n])["gamma_relative_error"]):.2f}%'
                            for n in RESOLUTIONS)
strong_fast_dt_refined=find('strong','fast',512,dt=.00008)
strong_fast_dt_error=100*float(strong_fast_dt_refined['gamma_relative_error'])
alfven_rates='、'.join(f'N{n}: {float(find("weak","alfven",n,dt=DT_CAPS[n])["gamma_fit_s"]):.2e}'
                      for n in RESOLUTIONS)
max_mass=max(abs(float(r['mass_relative_drift'])) for r in rows)
max_energy=max(abs(float(r['total_energy_relative_drift'])) for r in rows)
max_divb=max(abs(float(r['max_divB'])) for r in rows)
max_fgmres=max(float(r['max_fgmres_relative_residual']) for r in rows)
nonconverged=sum(int(r['nonconverged_newton']) for r in rows)
min_snapshots=min(int(r['snapshots']) for r in rows)
max_snapshots=max(int(r['snapshots']) for r in rows)
quality_rows=[find(c,m,512,dt=DT_CAPS[512]) for c,m in
              [('strong','fast'),('strong','slow'),('weak','fast'),
               ('weak','slow'),('weak','alfven')]]
quality_table=''.join(
    f'<tr><td>{r["case"]} {r["mode"]}</td><td>{r["cycles"]}</td>'
    f'<td>{100*float(r["eigenvector_relative_error_initial"]):.3e}%</td>'
    f'<td>{100*float(r["eigenvector_relative_error_final"]):.3f}%</td>'
    f'<td>{float(r["mass_relative_drift"]):+.2e}</td>'
    f'<td>{float(r["total_energy_relative_drift"]):+.2e}</td>'
    f'<td>{float(r["max_divB"]):.2e}</td>'
    f'<td>{r["nonconverged_newton"]}</td>'
    f'<td>{float(r["max_fgmres_relative_residual"]):.2e}</td></tr>'
    for r in quality_rows)
spatial_html=''.join(video(f'video_{case}_{mode}_n512_profiles',
    f'Figure 5 · {case} {mode} 動画: 6場の初期波形（固定した灰色破線）、各保存時刻の線形理論（黒線）、N=512の数値解（点）。1周期を表示。',
    base64.b64encode((HERE/f'video_{case}_{mode}_n512_profiles_poster.png').read_bytes()).decode())
    for _,case,mode in spatial_figs)
spatial_n128_html=''.join(video(f'video_{case}_{mode}_profiles',
    f'既存N=128 · {case} {mode}: 同じ背景と理論による空間分布動画。',
    images[tag]) for tag,case,mode in spatial_figs)
alfven_hires_poster=base64.b64encode((HERE/'video_weak_alfven_n512_profiles_poster.png').read_bytes()).decode()
alfven_hires_video=video('video_weak_alfven_n512_profiles',
    'Figure 7. Alfvén横速度・横磁場のN=512空間分布動画。初期波形は固定した灰色破線、黒線は各時刻の理論、点は数値解。',
    alfven_hires_poster)
alfven_n128_poster=base64.b64encode((HERE/'video_weak_alfven_profiles_poster.png').read_bytes()).decode()
alfven_n128_video=video('video_weak_alfven_profiles',
    '既存N=128 Alfvénの横速度・横磁場動画。',alfven_n128_poster)
paper_figure=fig('paper_wave_verification',
    '論文掲載候補: (a) 強輻射fastのFourier減衰と線形理論（片対数）、(b) 4 modeの減衰率超過とN⁻¹ガイド、(c) 位相速度相対誤差の絶対値とN⁻¹・N⁻²ガイド（ともに両対数）。N系列ではCFLによりdtも変化する。')
paper_alfven=fig('paper_wave_alfven_control',
    '補助図候補: Alfvén modeの1周期後の相対振幅・位相誤差を解像度に対して両対数表示。破線はN⁻³・N⁻²のガイド。')
paper_timestep=fig('paper_wave_timestep_control',
    '補助図候補: 強輻射fastの格子固定dt対照。N=64とN=512で、時間刻みだけを変えたときの減衰率誤差を両対数表示。')
page=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>WOR-214 Narechania RMHD波の減衰検証</title><style>
:root{{font-family:"Yu Gothic","Meiryo","Hiragino Kaku Gothic ProN",system-ui,sans-serif;font-size:19px;line-height:1.7;color:#1d2935}}
body{{max-width:1200px;margin:2rem auto;padding:0 1.3rem}}h1{{font-size:2rem;line-height:1.35}}h2{{font-size:1.5rem;margin-top:2.5rem;border-bottom:2px solid #7899ae}}h3{{font-size:1.2rem;margin-top:1.8rem}}p,li{{max-width:95ch}}.lead{{background:#eaf3f7;padding:1rem 1.2rem;border-left:5px solid #0072B2}}.caution{{background:#fff2dc;padding:.8rem 1rem}}table{{border-collapse:collapse;width:100%;font-size:.78rem;line-height:1.35;margin:1rem 0}}th,td{{border:1px solid #bac9d3;padding:.45rem .55rem;text-align:left;white-space:nowrap}}th{{background:#e4eef4}}.scroll{{overflow-x:auto}}figure{{margin:2rem 0;text-align:center}}figure img,figure video{{width:100%;max-width:1100px;height:auto}}figcaption{{font-size:.9rem;color:#4c5f6d;font-weight:600}}.eq{{font-family:"Liberation Serif",serif;background:#f2f5f7;white-space:pre-wrap;padding:1rem;overflow:auto}}code{{background:#edf1f4;padding:.08rem .25rem}}a{{color:#086496}}@media(max-width:650px){{:root{{font-size:17px}}}}</style></head><body>
<h1>Radiative MHD wave の減衰検証<br><small>Narechania et al. (2025) に基づくWOR-214追加解析</small></h1>
<p class="lead">2026-12-12。原論文の静止・一様・光学的厚いRMHD線形化を独立した8変数固有値問題で再現した。固定Athena++ NR-FLD solverで、弱/強輻射のfast・slowを周期境界の純粋複素固有modeとして実行し、Fourier振幅・位相を比較した。主な結果：強輻射fastの減衰率誤差はN=64/128/256/512で{strong_fast_errors}。原論文の境界駆動Figureとは測定量が異なる。論文採用は著者判断。</p>
<h2>1. 原論文の検証設計</h2><p><a href="https://arxiv.org/html/2503.02764v1">Narechania et al., A&amp;A 696 A131 (2025)</a> の§4.3、Appendix B、Eq. (87)、Tables 2–3、Figures 9–16を確認した。原論文は40波長（強輻射fastのみ10波長）の領域で左端1波長を理想MHD解に上書きして右向き波を境界駆動し、空間方向の振幅減衰を測る。理想MHD固有ベクトルの初期化ではガス・輻射の温度変化を避けるため等温音速を使い、放射摂動は独立の厳密固有ベクトルではない。本試験は1波長の周期箱にAppendix Bの複素固有ベクトルを直接入れて時間減衰を測る。周期境界を選ぶと外部からの連続駆動、流入条件、立ち上がりの過渡応答を取り除き、ひとつの実数kに対する複素ωと固有ベクトルをFourier係数から直接検査できる。周期箱の質量・全エネルギー保存性も明確に評価できる。</p>
<h2>2. 8変数の独立線形固有値問題</h2><p>U=(δρ,δvₓ,δvᵧ,δv_z,δBᵧ,δB_z,δp,δE)ᵀ、摂動∝exp[i(kx−ωt)]。B₀=(Bₓ,0,B_z)。磁場はB[G]/√(4π)を方程式の単位として使う。s=−iωとおきdU/dt=A U。行列要素はAppendix BのEqs. (69)–(75)から実装し、正規化は固有値を変えない対角相似変換に限った。</p>
<div class="eq">∂tδρ = −ikρ₀δvₓ
ρ₀∂tδvₓ = −ik(δp+δE/3+B_zδB_z)
ρ₀∂tδvᵧ = +ikBₓδBᵧ;   ∂tδBᵧ = +ikBₓδvᵧ
ρ₀∂tδv_z = +ikBₓδB_z;  ∂tδB_z = −ikB_zδvₓ+ikBₓδv_z
∂tδp = −ikγp₀δvₓ +(γ−1)Q
∂tδE = −ik(4E₀/3)δvₓ −Q−Dk²δE
Q=cκρ₀[δE−4E₀(δp/p₀−δρ/ρ₀)],  D=c/(3κρ₀).</div>
<p>QはPlanck熱交換、δE/3は輻射力、4E₀/3は移流と輻射圧仕事、Dk²はFLD拡散。Alfvénの(δvᵧ,δBᵧ)が独立2×2ブロックとなり、ω=±kv_Axは実数で放射による物理減衰を持たない。残る6×6が前回WOR-214の(δρ,δuₓ,δuᵧ,δBᵧ,δe_g,δE)に対応する。紙面のz偏波をAthena++のy偏波へ回転し、δp=(γ−1)δe_gで変換すれば各行列要素が一致する。</p>
{fig('figure_1_eigenvalues','Figure 1. Appendix Bの8根。Alfvén減衰0は表示下限10⁻¹¹に置いた。軸は物理単位。')}
<h3>Tables 2–3 の再現</h3><p>以下はω [s⁻¹]。公表表の5–6桁の背景・定数を使ったため、特に強輻射の減衰と速いradiative diffusion根に最大約0.04%の差が残る。表値を強制的に合わせるために状態を調整していない。</p><div class="scroll"><table><tr><th>背景</th><th>mode</th><th>Re ω 独立</th><th>Im ω 独立</th><th>Re ω 文献</th><th>Im ω 文献</th></tr>{root_table}</table></div>
<h2>3. 原論文との方程式・単位の照合</h2><p>原論文はcomoving-frameでE,F,Pとκ_P=κ_E=κ_F=0.4 cm² g⁻¹を使い、O(v/c)高次項を省く。Athena++はmixed-frameのexplicit放射力、radiation advection、implicit熱交換・拡散を使う。今回の静止・一様・熱平衡背景では、背景Fと∇Eは0で、速度×放射勾配やv²項は線形で消える。λ→1/3、P=EI/3、κ_P=κ_R=0.4を与えると上の8変数式に帰着する。離散operatorや有限振幅まで同一という意味ではない。</p>
<p>物理入力はρ₀=3.216×10⁻⁹ g cm⁻³、Bₓ=B_z=330.14 G、γ=5/3、τ_λ=1000、λ=7.77363184×10¹¹ cm。弱輻射はp₀=1.734×10⁴、E₀=8.60834×10³ erg cm⁻³、強輻射はp₀=4.335×10⁴、E₀=3.3626331×10⁵ erg cm⁻³。原論文のTとAthena++のR_gas採用値が少し異なるため、コード入力のμを約0.503638に調整し、掲載されたp₀とE₀を厳密に再現した。これは物理状態を変える操作ではない。原論文は弱輻射β=1と記すが、記載Bとpを通常のβ=8πp/B²に代入すると約2となるため、比較では記載されたBとpを優先した。</p>
<h2>4. 周期箱の数値設定と固有mode</h2><p>1波長×(8/N)×(8/N)の3D周期格子、8³ MeshBlock、VL2/2次再構成、CFL 0.2、HLLD-FLD、mixed-frame on、Newton/FGMRES各10⁻⁸。N=64/128/256/512を弱/強輻射のfast・slow各条件で実行。N=256/512ではAlfvénも追加した。各runで1周期を{min_snapshots}–{max_snapshots}時刻に保存し、密度Fourier係数のlog振幅とunwrapした位相を全時刻の直線fitでΓとω_rへ変換した。Alfvénだけは横速度を追跡した。初期の8場固有ベクトル相対誤差は主な圧縮波で約10⁻¹¹以下。振幅10⁻⁵と3×10⁻⁶の強輻射fast N64は減衰率誤差7.708128%と7.708135%で実質一致。</p>
<h2>5. Fourier振幅と位相</h2>{fig('figure_2_decay','Figure 2. 4条件のFourier振幅（初期振幅で正規化、縦軸は対数）。黒線は物理的時間減衰、点はAthena++。粗格子で余分な数値減衰が見える。')}{fig('figure_4_phase','Figure 3. 理論位相からの差。位相はunwrapして比較。')}
<h2>6. 理論値と測定値</h2><p>位相速度は c_ph=Re(ω)/k、k=2π/λ。Table 2–3との複素ω比較は第2節、実測のc_phとΓ=−Im(ω)は下表で分けて示す。</p><div class="scroll"><table><tr><th>条件</th><th>Nx</th><th>c理論 [cm s⁻¹]</th><th>c測定 [cm s⁻¹]</th><th>c誤差</th><th>Γ理論 [s⁻¹]</th><th>Γ測定 [s⁻¹]</th><th>Γ超過</th></tr>{summary_table}</table></div>
{fig('figure_3_convergence','Figure 4. 左は減衰率超過とN⁻¹ガイド、中央は位相速度相対誤差の絶対値とN⁻¹・N⁻²ガイドを両対数表示。ガイドは観測値のfitではない。強輻射slow・N=512の位相速度誤差だけは負なので、符号は表を参照。右は強輻射fastの固定N=64/512におけるdt感度。')}
<p>強輻射fastのΓ超過はN=64/128/256/512で{strong_fast_errors}。固定N64でdt capを0.002→0.00075へ下げると7.7→4.6%。固定N512で平均dtを約半分にした対照ではΓ超過が0.91%→{strong_fast_dt_error:.2f}%に変化した。N系列ではCFLにより実際のdtも小さくなるため、この図だけから純粋な空間収束次数は求めない。全条件で高解像度ほど理論値に近づくかを確認する。</p>
<h2>7. 各modeの空間分布</h2><p>以下の主動画はN512計算の保存時刻を順に表示し、最後の状態を1秒保持する。灰色破線の初期波形と縦軸範囲は固定した。黒線は各時刻の厳密な時間固有mode、点は数値結果である。各時刻で同じ場の空間平均を引いて表示したため、初期からの振幅低下を各場で読める。原論文のB_zに対応する横磁場はAthena++入力ではB_yへ回転した。8場複素Fourierベクトルを密度係数で正規化した最終時刻の理論固有ベクトルとの相対誤差は、N128で弱fast 0.170%、弱slow 0.162%、強fast 0.396%、強slow 0.328%である。初期時刻は各10⁻¹¹以下であり、初期化の混入と進行後の数値誤差を区別できる。</p>{spatial_html}<details><summary>既存N=128の動画を開く</summary>{spatial_n128_html}</details>
<h2>8. Alfvén対照と保存性</h2><p>原論文Figure 9とEq. (30)に相当するAlfvén対照は、輻射と直接結合しない横偏波を用いた。理論Γ=0。実測Γ [s⁻¹] は{alfven_rates}であり、輻射による物理減衰ではない。放射Eの一次摂動は初期化していない。Figure 6は1周期後Tの振幅偏差 |A(T)/A(0)−1| と相対位相誤差 |φ数値(T)−φ理論(T)|/(2π) を、解像度に対して両対数表示する。破線のN⁻³とN⁻²は傾きを読むためのガイドである。</p>{fig('figure_6_alfven','Figure 6. Alfvén横速度の1周期後の相対振幅偏差（左）と理論からの相対位相誤差（右）。両対数軸。理論の輻射減衰は0で、表示されたずれは数値的。')}{alfven_hires_video}<details><summary>既存N=128 Alfvén動画を開く</summary>{alfven_n128_video}</details>
<h3>Alfvénの振幅偏差がN⁻³に近い理由</h3><p>4点の実測から、振幅偏差の両対数傾きは−3.06、位相偏差は−1.92である。1周期後の振幅偏差はN=64/128/256/512で順に1.739×10⁻³、2.075×10⁻⁴、2.495×10⁻⁵、3.028×10⁻⁶。Alfvén波の理論減衰は0なので、これは数値的な振幅減衰である。2次精度の波動法でも、位相ずれと振幅減衰の先頭項は同じ次数である必要はない。</p>
<div class="eq">1次元の平滑な移流波を2次のMUSCL–Hancock法で解く模式例：
log G(θ) = −i Cθ + i a(C)θ³ − b(C)θ⁴ + …,  θ=kΔx,  C=cΔt/Δx
a(C)=C(−2C²+3C−1)/12,  b(C)=C(1−C)(C²−C+1)/8 &gt;0（0&lt;C&lt;1）
1周期のstep数 ∝1/Δx なので、位相誤差 ∝Δx²、−log[A(T)/A(0)] ∝Δx³。
振幅偏差が小さいとき、|A(T)/A(0)−1| ≈ −log[A(T)/A(0)] ∝N⁻³。</div>
<p>この式は振幅と位相で異なる傾きが現れる仕組みを示す単純な特性波モデルであり、Athena++のVL2・HLLD離散演算子そのものの厳密な展開ではない。実測傾きとの整合から、Alfvén波ではこの高次の散逸項が支配的と解釈できる。ただしN系列ではCFLによりdtも変わるため、N⁻³を純粋な空間精度や計算法全体の形式精度とは呼ばない。輻射と結合するfast/slowの減衰率誤差はFigure 4でおおむねN⁻¹に近く、別の誤差項が支配する。</p>
<p>全runの質量・総エネルギー相対drift、max|divB|、Newton非収束件数、FGMRES最大相対残差は <code>wave_summary.csv</code> に記録した。全runでNewton非収束{nonconverged}。全runを通じた最大絶対質量drift {max_mass:.2e}、最大絶対総エネルギーdrift {max_energy:.2e}、最大|divB| {max_divb:.2e}、FGMRES最大相対残差 {max_fgmres:.2e}（閾値10⁻⁸）。個々の値はCSVを参照。</p><h3>N=512の固有ベクトル・保存性・solver診断</h3><div class="scroll"><table><tr><th>条件</th><th>cycle</th><th>固有ベクトル誤差 初期</th><th>固有ベクトル誤差 最終</th><th>質量drift</th><th>全エネルギーdrift</th><th>max|divB|</th><th>Newton非収束</th><th>FGMRES最大相対残差</th></tr>{quality_table}</table></div>
<h2>9. 空間減衰と時間減衰の違い</h2><p>本試験は実数kを固定して複素ω=ω_r−iΓを測る初期値問題。原論文は実数の駆動周波数に対する複素k=k_r+iαの境界値問題で、振幅∝exp(−αx)を測る。両者は同じ分散関係F(ω,k)=0の別の切り方であり、α=Γ/(ω_r/k)は一般に厳密ではない。弱減衰の一次近似ではα≈Γ/v_g（v_g=∂ω_r/∂k）で、分散が弱くv_g≈位相速度のときに原論文のΓ/cに近づく。この報告のFigure 2–5を原論文Figure 11–16と数値的に直接重ねない。</p>
<h2>10. 論文掲載候補・制約</h2><p>候補はFigure 2の強輻射fast振幅とFigure 4の減衰収束を一組にした図。純mode初期化と物理減衰・数値拡散の分離が明確。図の(a)は輻射の物理的減衰、(b)(c)は振幅と位相の両方が理論へ近づくことを示す。Alfvén補助図は放射と結合しない波の数値的減衰を対照として示す。原論文の境界駆動は今回再実行しておらず、空間減衰の直接再現を主張しない。N=512まで確認したがNとdt capを同時に変えており、空間誤差と時間誤差の完全な分離は今後の課題である。FLDの光学的に薄い領域、背景流・成層・変動opacityは対象外。前回WOR-214報告書、production solver、default設定、論文TeXは変更していない。</p>{paper_figure}{paper_alfven}{paper_timestep}
<h2>11. 再現性</h2><p>source固定commit <code>54494e9ee31c8abf87e2a7b9429748516383dd5d</code>、src tree <code>62db17d416cd7f2e733b134d95f939a7c33746cf</code>。新規変更は検証専用PGen、参照・解析・報告script。runごとのinput、setup、raw HDF、log、Fourier時系列とSHAは <code>run_manifest.json</code>、集計は <code>wave_summary.csv</code>、公表Table比較は <code>table23_reproduction.csv</code>。ローカルGNUビルドとXD Intel MPIビルドのbinary SHA、PGen SHA、XD Slurm job IDはrun別に記録した。XDの投入script・module・失敗したpilotの記録は <code>xd_hires_20261212/</code> に保存した。</p></body></html>'''
(HERE/'WOR214_Narechania_RMHD_wave_report.html').write_text(page)
print(HERE/'WOR214_Narechania_RMHD_wave_report.html')
