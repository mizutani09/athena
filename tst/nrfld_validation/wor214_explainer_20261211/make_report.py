#!/usr/bin/env python3
"""Rebuild the WOR-214 discussion report from archived runs, without new solves."""
from pathlib import Path
import base64, csv, html, json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.linalg import expm, eig

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'wor213_review_20261209'
RAW = Path('/home/kosuke/simulation/wor213_runs_20261209/wave_final_v2')
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(OLD))
from nrfld_validation.io import read_athdf
from magnetosonic_linear_reference import matrix, amplitudes, K, GAMMA

plt.rcParams.update({'font.size': 9, 'axes.linewidth': .8, 'lines.linewidth': 1.4,
                     'savefig.dpi': 180, 'pdf.fonttype': 42})
pilot = list(csv.DictReader((OLD/'magnetosonic_pilot.csv').open()))
linear = list(csv.DictReader((OLD/'magnetosonic_linear_reference.csv').open()))
controls = list(csv.DictReader((OLD/'magnetosonic_controls.csv').open()))
additional = list(csv.DictReader((HERE/'additional_runs.csv').open()))
manifest = json.loads((OLD/'magnetosonic_run_manifest.json').read_text())
figures = {}

def save(name, fig):
    fig.tight_layout()
    fig.savefig(HERE/f'{name}.png')
    fig.savefig(HERE/f'{name}.pdf')
    plt.close(fig)
    figures[name] = base64.b64encode((HERE/f'{name}.png').read_bytes()).decode()

def state(n, endpoint, step):
    return read_athdf(RAW/f'wave_n{n}_{endpoint}'/f'rmhd_wave.prim.{step:05d}.athdf')

def terms(d):
    m,u=amplitudes(d)
    A,*_=matrix(m[0],m[4]*(GAMMA-1),m[5],float(np.asarray(d['Bcc1']).mean()),m[3])
    return m,u,A

# Figure A: geometry.
fig,ax=plt.subplots(figsize=(6.8,2.8))
x=np.linspace(0,1,400)
ax.plot(x,.12*np.cos(2*np.pi*x),color='#2265a4')
ax.arrow(.13,.55,.55,0,width=.012,head_width=.10,color='#b25038',length_includes_head=True)
ax.arrow(.13,.55,.30,.30,width=.012,head_width=.10,color='#357a53',length_includes_head=True)
ax.text(.70,.58,r'$\mathbf{k}\parallel x$');ax.text(.43,.88,r'$\mathbf{B}_0=(1,1,0)$')
ax.text(.42,.40,r'$\theta=45^\circ$');ax.text(.67,-.24,r'$\delta\rho\propto\cos(2\pi x)$')
ax.set(xlim=(0,1),ylim=(-.33,1.05),xlabel='x / wavelength',yticks=[])
ax.spines[['left','right','top']].set_visible(False)
save('figure_A_geometry',fig)

def speeds(c, b, theta):
    va2=b*b; vax2=va2*np.cos(theta)**2
    root=np.sqrt(np.maximum((c*c+va2)**2-4*c*c*vax2,0))
    return np.sqrt(np.maximum(((c*c+va2+root)/2),0)),np.sqrt(np.maximum(((c*c+va2-root)/2),0))

# Figure B: equilibrium speed response, theoretical only.
fig,axs=plt.subplots(1,2,figsize=(8,3))
ratio=np.linspace(0,1,160); theta=np.pi/4
for b in (0,.6,np.sqrt(2)):
    ce=np.sqrt(1+(1+4*ratio)**2/(1.5+12*ratio))
    f,s=speeds(ce,b,theta)
    axs[0].plot(ratio,f,label=f'|B|={b:.2f}')
    if b: axs[0].plot(ratio,s,'--',color=axs[0].lines[-1].get_color())
for p in (0,.30332,1):
    ce=np.sqrt(1+(1+4*p)**2/(1.5+12*p))
    angle=np.linspace(0,np.pi/2,160)
    f,s=speeds(ce,np.sqrt(2),angle)
    axs[1].plot(np.degrees(angle),f,label=f'Pr/Pg={p:.2f}')
    axs[1].plot(np.degrees(angle),s,'--',color=axs[1].lines[-1].get_color())
axs[0].set(xlabel=r'$P_r/P_g$',ylabel='phase speed',title=r'$\theta=45^\circ$')
axs[1].set(xlabel='angle between k and B [deg]',title=r'$|B|=\sqrt{2}$')
for a in axs: a.grid(alpha=.2);a.legend(fontsize=7)
save('figure_B_speed_limits',fig)

# Figure C: roots of the archived six-variable continuum matrix.
d0=state(64,'baseline',0); m,u,A=terms(d0)
ev,V=eig(A); fast=min(ev,key=lambda z: abs(-z.imag/K-1.8369))
sigma_p=1e3; sigma_r=1e6; c_sim=10396.864236438027
fig,axs=plt.subplots(1,2,figsize=(8,3))
for scale in (0.01,.1,1,10,100):
    for diff_scale in (.01,.1,1,10,100):
        mat=A.copy()
        # Modify exchange and diffusion coefficients independently from the baseline matrix.
        exch=np.zeros_like(A)
        er=m[5];e=m[4];rho=m[0]; rate=c_sim*sigma_p
        exch[4,0]=rate*4*er/rho;exch[4,4]=-rate*4*er/e;exch[4,5]=rate
        exch[5,:]=-exch[4,:]
        mat-=exch;mat+=scale*exch
        mat[5,5]+=(1-diff_scale)*c_sim/(3*sigma_r)*K*K
        roots=eig(mat,left=False,right=False)
        wave=min(roots,key=lambda z: abs(-z.imag/K-1.8369))
        axs[0].scatter(diff_scale,-wave.imag/K,c=np.log10(scale),cmap='viridis',vmin=-2,vmax=2,s=22)
        axs[1].scatter(diff_scale,-wave.real,c=np.log10(scale),cmap='viridis',vmin=-2,vmax=2,s=22)
for a in axs:a.set_xscale('log');a.grid(alpha=.2);a.set_xlabel('diffusion coefficient / baseline')
axs[0].set(ylabel='fast phase speed',title='finite exchange and diffusion')
axs[1].set(ylabel='damping rate',title='color: exchange scaling')
sm=plt.cm.ScalarMappable(cmap='viridis',norm=plt.Normalize(-2,2));fig.colorbar(sm,ax=axs,label='log10 exchange scaling')
save('figure_C_finite_rates',fig)

# Figure D: all six field profiles at one period, compared to exp(A t) from actual t=0.
fig,axs=plt.subplots(2,3,figsize=(10.5,5.5))
names=['rho','vel1','vel2','Bcc2','press','Er']; labels=[r'$\delta\rho$',r'$\delta u_x$',r'$\delta u_y$',r'$\delta B_y$',r'$\delta P_g$',r'$\delta E_r$']
for n,color in [(16,'#ca6c2c'),(32,'#7b58a4'),(64,'#2265a4')]:
    d=state(n,'baseline',1); x=np.asarray(d['x1v']);t=float(d['Time'])
    m0,u0,aa=terms(state(n,'baseline',0)); pred=expm(aa*t)@u0
    for j,(name,label) in enumerate(zip(names,labels)):
        y=np.asarray(d[name]).mean(axis=(0,1));mean=m0[j] if j!=4 else m0[4]*(GAMMA-1)
        a=pred[j]*(GAMMA-1 if j==4 else 1)
        axs.flat[j].plot(x,(y-mean)/1e-5,'o',ms=2,color=color,label=f'N={n}')
        if n==64:axs.flat[j].plot(x,np.real(a*np.exp(1j*K*x))/1e-5,'k-',lw=1,label='linear ref')
        axs.flat[j].set(xlabel='x',ylabel=label+r' / $10^{-5}$');axs.flat[j].grid(alpha=.2)
axs.flat[0].legend(fontsize=7,ncol=2)
save('figure_D_profiles',fig)

# Figure E: two stored endpoints. Lines show continuum evolution, markers archived snapshots.
fig,axs=plt.subplots(1,2,figsize=(8,3))
tgrid=np.linspace(0,1/1.8369136545,120)
for n,color in [(16,'#ca6c2c'),(32,'#7b58a4'),(64,'#2265a4')]:
    m0,u0,aa=terms(state(n,'baseline',0)); line=np.array([(expm(aa*t)@u0)[0] for t in tgrid]);
    axs[0].plot(tgrid,np.abs(line)/abs(u0[0]),color=color,alpha=.55)
    axs[1].plot(tgrid,np.unwrap(np.angle(line/u0[0])),color=color,alpha=.55)
    for endpoint in ('quarter','baseline'):
        d=state(n,endpoint,1);_,u1=amplitudes(d);t=float(d['Time'])
        phase=np.angle(u1[0]/u0[0]);phase-=2*np.pi if endpoint=='baseline' else 0
        axs[0].plot(t,abs(u1[0])/abs(u0[0]),'o',color=color,ms=4)
        axs[1].plot(t,phase,'o',color=color,ms=4)
axs[0].set(xlabel='time',ylabel='density Fourier amplitude / initial')
axs[1].set(xlabel='time',ylabel='unwrapped density phase [rad]')
for a in axs:a.grid(alpha=.2)
save('figure_E_fourier_time',fig)

# Figure F: distinct amplitude, phase and vector errors.
fig,axs=plt.subplots(1,3,figsize=(10,3))
full=[r for r in linear if r['endpoint']=='baseline'];n=np.array([int(r['resolution']) for r in full])
for j,(key,label) in enumerate([('rho_amp_relative_error','|amplitude error|'),('rho_phase_error_rad','|phase error| [rad]'),('all_field_fourier_relative_l2','6-field relative L2')]):
    y=np.abs([float(r[key]) for r in full]);axs[j].loglog(n,y,'o-',color='#2265a4');axs[j].set(xlabel='cells / wavelength',ylabel=label);axs[j].grid(alpha=.2)
save('figure_F_convergence',fig)

# Figure G: control speeds and theoretical values.
fig,ax=plt.subplots(figsize=(6.8,3))
names=['B=0','tiny radiation','finite B + radiation']; ref=[float(controls[0]['speed_reference']),float(controls[1]['speed_reference']),float(full[-1]['fast_phase_speed_continuum'])]; measured=[float(controls[0]['speed_measured']),float(controls[1]['speed_measured']),float(pilot[-1]['speed_measured_phase'])]
xx=np.arange(3);ax.plot(xx,ref,'ks',label='reference');ax.plot(xx,measured,'o',color='#2265a4',label='measured')
ax.set(xticks=xx,xticklabels=names,ylabel='phase speed',ylim=(1.3,1.92));ax.grid(axis='y',alpha=.2);ax.legend()
save('figure_G_controls',fig)

# Figure H: isolate dt at fixed spatial resolution and extend N at fixed CFL.
fig,axs=plt.subplots(1,2,figsize=(8,3))
base_n64=full[-1]
for n,dt0,am0,ph0 in [(64,.0017012231317032557,float(base_n64['rho_amp_relative_error']),float(base_n64['rho_phase_error_rad'])),
                       (128,.0008506115658516279,float(next(r for r in additional if r['case']=='n128_baseline')['rho_amp_relative_error']),float(next(r for r in additional if r['case']=='n128_baseline')['rho_phase_error_rad']))]:
    vals=[(dt0,am0,ph0)]
    vals.extend((float(r['dt_cap']),float(r['rho_amp_relative_error']),float(r['rho_phase_error_rad'])) for r in additional if int(r['nx'])==n and r['case']!='n128_quarter')
    vals.sort()
    color='#2265a4' if n==64 else '#b25038'
    axs[0].plot([v[0] for v in vals],[100*v[1] for v in vals],'o-',color=color,label=f'N={n}')
    axs[1].plot([v[0] for v in vals],[v[2] for v in vals],'o-',color=color,label=f'N={n}')
for ax in axs:ax.set_xscale('log');ax.set_xlabel('dt cap');ax.grid(alpha=.2);ax.legend()
axs[0].set(ylabel='density amplitude error [%]',title='fixed N, varying dt')
axs[1].set(ylabel='phase error [rad]',title='fixed N, varying dt')
save('figure_H_dt_sensitivity',fig)

# Initial-vector projection; eigenvectors are ill conditioned for the very stiff thermal root.
coeff=np.linalg.solve(V,u); ix=np.argmin(abs(ev-fast)); weights=np.abs(coeff)/np.sum(np.abs(coeff))
vfast=V[:,ix]; af=np.vdot(vfast,u)/np.vdot(vfast,vfast)
mode_residual=float(np.linalg.norm(u-af*vfast)/np.linalg.norm(u))
report_metrics={'fast_eigenvalue':[float(fast.real),float(fast.imag)],'best_fit_fast_mode_relative_residual':mode_residual,'raw_eigenbasis_coefficient_fraction_fast':float(weights[ix]),'raw_eigenbasis_condition_number':float(np.linalg.cond(V)),'all_eigenvalues':[[float(z.real),float(z.imag)] for z in ev],'figures':list(figures)}
(HERE/'analysis_metrics.json').write_text(json.dumps(report_metrics,indent=2))

def img(name, caption):
    return f'<figure><img src="data:image/png;base64,{figures[name]}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'

table=''.join(f'<tr><td>{r["resolution"]}</td><td>{100*float(r["rho_amp_relative_error"]):+.3f}%</td><td>{float(r["rho_phase_error_rad"]):+.5f}</td><td>{float(r["all_field_fourier_relative_l2"]):.5f}</td></tr>' for r in full)
additional_table=''.join(f'<tr><td>{r["case"]}</td><td>{r["cycles"]}</td><td>{100*float(r["rho_amp_relative_error"]):+.4f}%</td><td>{float(r["rho_phase_error_rad"]):+.6f}</td><td>{float(r["six_field_fourier_relative_l2"]):.6f}</td></tr>' for r in additional)
page=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>WOR-214 Radiative MHD wave 検証報告</title><style>
body{{font-family:"Noto Sans CJK JP","Yu Gothic",sans-serif;max-width:1120px;margin:2rem auto;padding:0 1.2rem;color:#192638;line-height:1.75}}h1,h2,h3{{color:#193a5c}}h2{{border-bottom:2px solid #aac5d9;margin-top:2.2rem}}.lead{{background:#eaf3f9;padding:1rem;border-left:5px solid #27689b}}figure{{margin:1.4rem auto;text-align:center}}figure img{{max-width:100%;height:auto}}figcaption{{font-size:.86rem;color:#546473}}table{{border-collapse:collapse;width:100%;margin:1rem 0}}th,td{{border:1px solid #b6c5d1;padding:.42rem;text-align:left}}th{{background:#e8eff5}}.eq{{font-family:serif;white-space:pre-wrap;background:#f5f7f9;padding:.7rem;overflow-x:auto}}code{{background:#edf1f4;padding:.1rem .25rem}}.note{{background:#fff4df;padding:.7rem}}a{{color:#145b91}}small{{color:#52616d}}</style></head><body>
<h1>WOR-214 Radiative MHD wave：理論と数値結果</h1><p class="lead">2026-12-11 議論用版。固定Athena++ NR-FLDソルバの既存8 runを再解析し、その後5つの小規模追加runを独立ディレクトリで行った。論文採用は未決定。主張できる範囲は「光学的に厚い斜め磁場中のfast mode、有限輻射圧、有限交換・拡散を含む単一条件の定量検証」。</p>
<h2>1. 目的と既存成果</h2><p>磁場と輻射圧を同時に有限にした波について、速度だけでなく複素振幅、減衰、位相、保存性を独立した連続系解と照合する。既存のWOR-94は微小輻射圧のMHD solver極限とB=0 shock solver極限であり、本試験の有限B・有限Pradを代替しない。WOR-94ではOrszag–TangのHLLD対HLLD-FLDの最大相対差が初期E_r=10⁻⁸で2.916×10⁻⁹、10⁻¹²で2.915×10⁻¹³、10⁻²⁰で倍精度出力上ゼロ。B=0 Mach-2 shockのHLLC-FLD対HLLD-FLDは全比較場で倍精度出力上一致した。ただしこのWOR-94は2026-11-06時点の別source SHAの短時間極限試験である。今回の既存8 runのraw HDFとlog、PGen、入力、CSVを再利用した。</p>
<h2>2. 通常のMHD波</h2><p>一様場B₀に対して Alfvén速度 v_A=|B₀|/√ρ、伝播方向成分 v_Ax=B₀·k̂/√ρ。音速 c を与えると圧縮性のfast/slow波は次の2根を持つ。Alfvén波は横偏波で速度 |v_Ax|、圧縮を一次で生まず輻射圧による直接の速度変化がない。entropy modeは波として伝播せず、輻射を加えると熱緩和・拡散の自由度が増える。</p><div class="eq">c²_(f,s) = ½[(c²+v_A²) ± √((c²+v_A²)²−4c²v_Ax²)]</div>
{img('figure_A_geometry','Figure A. 背景磁場B=(1,1,0)、x方向の波数と密度摂動。角度は45°。')}
<h2>3. 輻射で変わることと物理的極限</h2><p>背景はρ₀=P_g₀=1、γ=5/3、E_r₀=0.90996034、P_r₀=E_r₀/3=0.30332011、B₀=(1,1,0)。plasma β=2P_g/B²=1、v_A=√2=1.4142、gas音速√(γP_g/ρ)=1.2910。輻射は圧縮力を増し、熱交換はgasと輻射の温度を結び、拡散は位相ずれと減衰を作る。</p>
<div class="eq">交換・拡散なし: c_h²=(γP_g+4P_r/3)/ρ。今回のfast速度 1.864166。
強い交換・拡散無視: q=(P_g+4P_r)/(e_g+12P_r), e_g=P_g/(γ−1),
 c_eq²=[P_g+(P_g+4P_r)²/(e_g+12P_r)]/ρ。今回のfast速度 1.836914。</div><p>この二つは異なる熱力学的極限である。B=0では同じcがradiative acoustic速度になる。有限交換・有限拡散では実数速度だけでなく複素固有値を求める。理論だけで速度が変わることをFigure Bに示す。</p>
{img('figure_B_speed_limits','Figure B. LTE・拡散無視極限のfast（実線）/slow（破線）位相速度。計算結果ではなく理論掃引。')}
<h2>4. 線形化と分散関係</h2><p>摂動を exp[i(kx−ωt)] とし、U=(δρ,δuₓ,δuᵧ,δBᵧ,δe_g,δE_r)ᵀ。k=2π。均一・静止背景ではFLD limiter λ=1/3、圧力テンソルP_r=E_r I/3。σ_P=κ_PρL、σ_R=κ_RρL、χ=c_sim σ_P、D=c_sim/(3σ_R)。独立参照scriptの行列Aは dU/dt=A U で定義し、det(A+iωI)=0 がこの条件の分散関係である。</p>
<div class="eq">∂t δρ = −ikρ₀δuₓ
∂t δuₓ = −ik[(γ−1)δe_g+δE_r/3+BᵧδBᵧ]/ρ₀
∂t δuᵧ = +ik BₓδBᵧ/ρ₀
∂t δBᵧ = −ik Bᵧδuₓ+ik Bₓδuᵧ
∂t δe_g = −ik(e_g+P_g)δuₓ + χ[4E_r δρ/ρ₀−4E_r δe_g/e_g+δE_r]
∂t δE_r = −ik(4E_r/3)δuₓ − χ[4E_r δρ/ρ₀−4E_r δe_g/e_g+δE_r]−Dk²δE_r</div>
<p>交換項は δ(aT⁴)=4E_r(δe_g/e_g−δρ/ρ₀) を用いて導く。気体と輻射の交換は符号が逆で総エネルギーを保存する。放射workは 4E_r/3 ∇·u、拡散は −Dk²δE_r。静止かつ一様な背景のため、背景勾配に速度を掛ける項や速度二次のmixed-frame項は一次で消える。残る一次の放射移流・workは上式に含む。実装の全mixed-frame項を一般背景でこの6変数式へ無条件に置き換えられるとは主張しない。</p>
<p>6変数への縮約はx依存かつB_z=u_z=0の圧縮性平面内を選んだため、横方向Alfvén対とδBₓ=0（∇·B制約）を除く。6根には左右fast/slowとentropy/thermalの2根が入る。固有値 s の位相速度は −Im(s)/k、減衰率は −Re(s)。今回のfast根は c=1.836900、Γ=0.011621。slow根は |Im(s)|/k≈0.76078、減衰率≈0.01202である。残りの熱根は約−3.56×10⁷と−0.0496で、強い交換による急速な緩和と遅い拡散的緩和を表す。熱根の名称はこの係数条件の解釈であり、一般のentropy modeが常にこの二つの値を持つわけではない。</p>
{img('figure_C_finite_rates','Figure C. 独立6変数行列のfast根。交換率と拡散率を基準値から掃引した理論図。')}
<h2>5. 計算設定とその意図</h2><table><tr><th>項目</th><th>値・理由</th></tr><tr><td>背景</td><td>ρ=1、P_g=1、B=(1,1,0)、Pr/Pg=0.30332。磁気圧と輻射圧をともに無視できない条件。</td></tr><tr><td>波・摂動</td><td>λ_wave=1、ε=10⁻⁵、x周期、θ=45°。線形領域のLTE fast固有ベクトル。</td></tr><tr><td>時間尺度</td><td>周期0.544391、交換近似時間9.618×10⁻⁸、Fourier拡散時間7.309。周期/交換≈5.66×10⁶、周期/拡散≈0.0745。</td></tr><tr><td>光学的厚さ</td><td>τ_P=10³、τ_R=10⁶ / 波長。FLDの厚い極限を検証。</td></tr><tr><td>格子・境界</td><td>Nx=16/32/64、Ny=Nz=8、8³ MeshBlock、各方向周期、立方セル。</td></tr><tr><td>時間積分</td><td>VL2、xorder=2、CFL=0.2、PGen固定step上限 N16/32/64で約0.006805/0.003402/0.001701。実際のN64初期dt=0.001549。</td></tr><tr><td>陰解法</td><td>Newton/FGMRES閾値 各10⁻⁸、MG前処理、failure_policy=abort。8 runでbackupなし。</td></tr></table>
<p class="note">PGenはLTE fast固有ベクトルを初期化する。有限交換・拡散行列の厳密な単一固有ベクトルではない。N64の実際の初期HDFを有限率fast固有ベクトルへ最小二乗射影すると、6場のEuclidean normで相対残差 {mode_residual:.4%} が残る。これはslowやthermal等の混入と離散初期化の差の合計で、mode別の物理エネルギー割合ではない。比較には純粋fast指数関数ではなく、実際の初期HDFの全6変数Fourier係数 U(0) を exp(At) で伝播する。これにより初期の他mode混入も参照側に含める。</p>
<h2>6. 既存計算と参照解</h2><p>Figure Dは各場の1周期後空間分布。速度と磁場も比較し、密度だけで合否を決めない。Figure Eの線は6変数行列、点は保存されたHDFである。保存点は初期、1/4周期、1周期のみであり、連続的な時系列fitや瞬間減衰率の測定はできない。</p>{img('figure_D_profiles','Figure D. 1周期後の6場。点は既存計算、黒線はN64の初期状態を伝播した線形参照。')}{img('figure_E_fourier_time','Figure E. 密度Fourier振幅と位相。線は連続系参照、点は保存された二つの時刻。')}
<h2>7. 誤差・収束性・保存性</h2><p>1周期後の独立参照との比較。振幅誤差は物理的減衰を差し引いた残差、位相誤差は伝播速度の差、6場相対L2は複素Fourier係数の差である。物理減衰 e^(−ΓT)=0.99369。N64の密度実測/参照振幅比は0.99757で、物理減衰そのものではない。</p><table><tr><th>Nx</th><th>密度振幅誤差</th><th>位相誤差 [rad]</th><th>6場Fourier相対L2</th></tr>{table}</table><p>N64で位相速度1.83889、独立参照1.83690。総質量driftは丸め誤差、総MHD+輻射energy drift −3.39×10⁻¹⁵、max|divB|=3.91×10⁻¹³。3解像度は減少傾向を示すが、固定CFL相当のdtも同時に縮むため空間次数単独は決められない。</p>{img('figure_F_convergence','Figure F. 1周期後の振幅・位相・6場誤差。空間・時間誤差を合算した収束傾向。')}
<h2>8. 対照・追加計算</h2><p>既存B=0対照では位相速度 実測/参照=1.396633/1.397522、微小Prad/Pg=3.03×10⁻⁵対照では1.771233/1.770605。これらはWOR-214内の波動対照であり、WOR-94のshock/Orszag–Tangとは別試験。</p>{img('figure_G_controls','Figure G. 既存のB=0、微小輻射圧、有限B・有限輻射圧の速度比較。')}
<h3>2026-12-11の追加5 run</h3><p>固定binaryと同じinputを使用し、新規raw dataを <code>/home/kosuke/simulation/wor214_runs_20261211/</code> に保存した。N128の1/4周期pilotから開始し、正常終了と独立参照への一致を確認してからN128の1周期へ進んだ。さらにN64でdt capを1/2、1/4、N128で1/2にして時間誤差を調べた。以下の振幅・位相は有限率参照との差であり、物理減衰は差し引いてある。</p><table><tr><th>case</th><th>cycles</th><th>振幅誤差</th><th>位相誤差 [rad]</th><th>6場相対L2</th></tr>{additional_table}</table><p>N128の1周期6場相対L2は0.000857で、既存N64の0.003254から約3.80倍減少した。N128・dt半分では0.000931。固定N64でdtを小さくすると振幅誤差は単調に縮むが位相誤差の絶対値は増える。したがって既存N64の位相一致には空間誤差と時間誤差の相殺が含まれる。時間誤差を単純な一つの次数へfitしない。追加5 runのNewtonはすべて収束し、非収束0。divB・総energy driftは追加CSVに記録した。</p>{img('figure_H_dt_sensitivity','Figure H. 固定Nxでdt capを変更した1周期後の振幅・位相誤差。空間誤差との相殺を示す。')}
<h2>9. 現時点の主張と制約</h2><p>光学的に厚い、強い熱交換かつ弱い拡散の有限B・有限Pr条件で、fast modeが有限率線形参照へ解像度とともに近づく。N128とdt感度を追加したが、厳密な空間次数、slow/Alfvén mode、交換と拡散の広い領域、FLDが不適切な薄い領域は未検証。次段階は有限率に合わせた固有ベクトルによる純mode試験と独立のslow/Alfvén対照を優先する。</p><p>磁化輻射shockの既存実現性調査では、Lowrie–Edwardsの準解析参照は非磁化grey RHD、MPI-AMRVACの磁化shockは緩和後の数値profileで、現行closureに一致する独立BVP参照ではないと整理した。垂直磁場を含む定常BVPを新しく作るには、質量流束とB_t/ρ、磁気エンタルピーを含む総エネルギー流束、放射force・mixed-frame・FLD ODE、上下流とsubshockの接続を一致させ、まずB=0と無輻射MHDの極限で独立に検証する必要がある。この参照ができるまで大規模磁化shockの新規図は保留する。</p>
<h2>10. 論文掲載候補と判断点</h2><p>単一の補助FigureならFigure Dの密度・輻射エネルギー分布とFigure Fの6場誤差を組み合わせる案。速度・振幅・位相を同じ図に詰め込む前に、共同研究者と論文上の主張範囲を決める。図のフォント・線幅は一般的な論文用設定にし、採用前に既存TeXのFigureスタイルと最終照合する。</p>
<h2>11. 出典と再生成</h2><p>固定solver commit <code>54494e9ee31c8abf87e2a7b9429748516383dd5d</code>、src tree <code>62db17d416cd7f2e733b134d95f939a7c33746cf</code>、verification PGen SHA256 <code>{manifest['verification_pgen_sha256']}</code>、input SHA256 <code>{manifest['input_sha256']}</code>、binary SHA256 <code>{manifest['binary_sha256']}</code>。既存runのcommandとraw pathは既存manifest、追加runのcommandとraw SHAは <code>additional_run_manifest.json</code>。初期2-step pilotの上書き履歴は既存WOR-214記録に残す。</p>
<p>一次文献：<a href="https://arxiv.org/abs/astro-ph/0304348">Blaes & Socrates (2003)</a>は厚い媒質の局所R(M)HD波だが背景flux・成層に伴う駆動も扱う。<a href="https://arxiv.org/abs/astro-ph/0611003">Krumholz et al. (2007)</a>はmixed-frame FLDの項の次数を整理。<a href="https://arxiv.org/abs/1306.0010">Skinner & Ostriker (2013)</a>はM1二モーメントのRHD線形波を検証し、closureが異なる。<a href="https://arxiv.org/abs/1403.6126">Jiang et al. (2014)</a>は角度依存transferを解き、closureが異なる。<a href="https://arxiv.org/abs/2503.02764">MPI-AMRVAC RMHD-FLD (2025)</a>はFLDの線形波検証に近いが、方程式と係数は本scriptで現行実装へ合わせた。文献の分散根をそのまま正解にはしていない。</p>
<p><small>再生成: <code>python3 tst/nrfld_validation/wor214_explainer_20261211/make_report.py</code>。必要: numpy, scipy, matplotlib, h5py。raw dataは上記manifestのパスに置く。</small></p></body></html>'''
(HERE/'WOR214_radiative_mhd_wave_report.html').write_text(page)
print(HERE/'WOR214_radiative_mhd_wave_report.html')
