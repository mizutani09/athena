#!/usr/bin/env python3
"""Self-contained Japanese handoff for the 3D oblique RMHD wave experiment."""
import argparse,base64,csv,html,json,math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
MODES=(('strong','fast'),('strong','slow'),('weak','fast'),('weak','slow'),('strong','alfven'))

def read_csv(p):return list(csv.DictReader(p.open())) if p.exists() else []
def esc(v):return html.escape(str(v))
def fmt(v,typ='.3g'):
    try:return format(float(v),typ)
    except (ValueError,TypeError):return '—'
def image(out,name,caption):
    p=out/f'{name}.png'
    if not p.exists():return ''
    data=base64.b64encode(p.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{esc(caption)}"><figcaption>{esc(caption)} <a href="{esc(name)}.pdf">PDF</a></figcaption></figure>'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,default=HERE/'results')
    a=ap.parse_args();summary=read_csv(a.root/'summary.csv');fits=read_csv(a.out/'time_extrapolated.csv')
    fig=lambda name,cap:image(a.out,name,cap)
    mainrows=[]
    for r in summary:
        if abs(float(r['cfl'])-.2)>1e-8:continue
        stem=f"rect_{r['case']}_{r['mode']}_n{r['n']}_cfl0.2"
        if r['run']==stem or (int(r['n'])>384 and r['run'] in (stem+'_mb32',stem+'_mb64')):
            mainrows.append(r)
    high=max([int(r['n']) for r in mainrows] or [0])
    gridrows=''
    for n in sorted({int(r['n']) for r in mainrows}):
        gridrows+=f'<tr><td>{n}</td><td>{n}×{n//2}×{n//3}</td><td>{n*(n//2)*(n//3):,}</td><td>{n/math.sqrt(14):.1f}</td></tr>'
    extension_rows=''
    for r in sorted((r for r in mainrows if int(r['n'])>=768),key=lambda r:(int(r['n']),r['case'],r['mode'])):
        extension_rows+=f'<tr><td>{r["case"]} {r["mode"]}</td><td>{r["n"]}</td><td>{fmt(r["gamma_rel_error"],".3e")}</td><td>{fmt(r["omega_rel_error"],".3e")}</td><td>{fmt(r["mean_dt"],".3e")}</td></tr>'
    extension_note=(f'<h2>高解像度拡張</h2><p>N₁≥768 の標準 CFL 完了runを以下に示す。'
                    f'各格子のCFL別runと時間外挿はFigure 7およびCSVを参照。N₁=1536 のslowには時間外挿用の追加CFLがない場合がある。</p>'
                    f'<table><tr><th>条件</th><th>N₁</th><th>Γ相対誤差</th><th>ω相対誤差</th><th>平均Δt</th></tr>{extension_rows}</table>') if extension_rows else ''
    if high>=768:
        paper_note=('論文図は、4つのfast/slowについて固定格子での時間誤差と、時間外挿後の空間残差を組にした上の図を優先候補とする。'
                    'Alfvénは輻射減衰を持たない対照として空間profileとFourier時系列で示し、その収束指数を今回のFLD精度の根拠には使わない。'
                    '白抜きの外挿点と、CFL系列が不足するslowの最高解像度を明記する。')
        paper_fig=''
    else:
        paper_note=('主図の候補は、4条件の物理減衰率誤差と輻射減衰を持たないAlfvén位相誤差を組にした下図。'
                    '時間次数の根拠にはFigure 7を添える。最終的な採用は著者判断。')
        paper_fig=fig('paper_candidate_3d_convergence','論文Figure候補。左は4つのradiative fast/slow modeの物理減衰率誤差、右は物理的な輻射減衰がないAlfvénの位相誤差。標準CFL系列のため左は時間と空間の誤差を含む。')
    p192=[float(r['time_order_p']) for r in fits if int(r['n'])==192 and
          r['case'] in ('strong','weak') and r['mode'] in ('fast','slow') and
          r['time_order_p'] not in ('','nan')]
    time_result=(f'{min(p192):.3f}–{max(p192):.3f}' if p192 else '集計中')
    quality={key:max([float(r[key]) for r in mainrows] or [float('nan')]) for key in ('mass_drift','total_energy_drift','divb_max','fgmres_max_relative_residual')}
    failed=sum(int(r['newton_failed']) for r in mainrows)
    tr=''
    qualityrows=''
    for case,mode in MODES:
        vals=sorted((r for r in mainrows if r['case']==case and r['mode']==mode),key=lambda x:int(x['n']))
        if not vals:continue
        r=vals[-1]
        if mode=='alfven':
            damping='理論0; 数値 '+fmt(r['gamma_num']);error='—'
        else:
            damping=fmt(r['gamma_num'])+' / '+fmt(r['gamma_ref']);error=fmt(100*float(r['gamma_rel_error']),'.2f')+'%'
        tr+=f"<tr><td>{case} {mode}</td><td>{r['n']}</td><td>{damping}</td><td>{error}</td><td>{fmt(100*float(r['omega_rel_error']),'.2f')}%</td><td>{fmt(r['mean_dt'])}</td></tr>"
        qualityrows+=f"<tr><td>{case} {mode}</td><td>{r['n']}</td><td>{fmt(r['mass_drift'],'.2e')}</td><td>{fmt(r['total_energy_drift'],'.2e')}</td><td>{fmt(r['divb_max'],'.2e')}</td><td>{r['newton_failed']}</td><td>{fmt(r['fgmres_max_relative_residual'],'.2e')}</td></tr>"
    time_order_rows=''
    for case,mode in MODES[:4]:
        vals=sorted((r for r in fits if r['case']==case and r['mode']==mode and int(r['n_dt'])>=3),key=lambda x:int(x['n']))
        for r in vals:time_order_rows+=f"<tr><td>{case} {mode}</td><td>{r['n']}</td><td>{fmt(r['time_order_p'],'.2f')}</td><td>{r['n_dt']}</td></tr>"
    orderrows=''
    for case,mode in MODES[:4]:
        vals=sorted((r for r in fits if r['case']==case and r['mode']==mode),key=lambda x:int(x['n']))
        if len(vals)<2:continue
        n=np.array([int(r['n']) for r in vals]);err=np.array([abs(float(r['dt0_relative_error'])) for r in vals]);
        keep=(err>0)
        order=-np.polyfit(np.log(n[keep]),np.log(err[keep]),1)[0] if keep.sum()>=2 else float('nan')
        orderrows+=f'<tr><td>{case} {mode}</td><td>{", ".join(map(str,n))}</td><td>{fmt(order,".2f")}</td><td>{fmt(err[-1],".3g")}</td></tr>'
    body=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>WOR-214 3D斜め伝播 RMHD wave</title>
<style>body{{font-family:"Noto Sans JP","Yu Gothic","DejaVu Sans",sans-serif;max-width:1150px;margin:2.2rem auto;padding:0 1.3rem;color:#17212b;line-height:1.72}}h1{{font-size:1.9rem}}h2{{margin-top:2.4rem;border-bottom:2px solid #dae4ed;padding-bottom:.25rem}}.lead{{font-size:1.08rem;color:#35475a}}.note{{background:#edf4f9;border-left:4px solid #0072B2;padding:.8rem 1rem}}.warn{{background:#fff3e6;border-left:4px solid #D55E00;padding:.8rem 1rem}}figure{{margin:1.2rem 0 2rem}}figure img{{width:100%;max-width:1040px;height:auto;border:1px solid #e7edf2}}figcaption{{font-size:.88rem;color:#425469}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}td,th{{border-bottom:1px solid #dce4ea;padding:.35rem .5rem;text-align:right;overflow-wrap:anywhere}}td:first-child,th:first-child{{text-align:left}}.eq{{font-family:"STIX Two Math","Cambria Math",serif;display:block;background:#f5f8fb;padding:.8rem 1rem;overflow-x:auto}}code{{background:#f2f5f7;padding:.1em .25em}}a{{color:#00639c}}</style></head><body>
<h1>WOR-214：3D斜め伝播 Radiative MHD wave 検証</h1>
<p class="lead"><a href="https://arxiv.org/html/2503.02764v1">Narechania et al. (2025)</a>の強輻射・弱輻射パラメータで、fast/slow各2条件とAlfvén対照を、一様な3D周期箱で独立線形固有modeとして励起する。高解像度の試験と時間・空間誤差の分離を目的とする。</p>
<p class="note">この報告は得られたrunを自動集計する。現在、主系列で少なくとも1条件が完了した最大解像度は <strong>N₁={high}</strong>。N₁=192で4つのmagnetosonic modeから実測した減衰率の時間次数は <strong>{time_result}</strong>。表の値と図は完了した計算だけを含む。論文への採用は著者判断。</p>
<h2>1. なぜ3Dで試すか</h2><p>既存WOR-214は波がx₁方向だけに変化するため、磁場は斜めでも空間微分は1方向だった。ここでは<strong>波の位相がx₁,x₂,x₃すべてで変化</strong>し、流体輸送、CT磁場更新、FLD拡散の3方向を同時に確認する。WOR-216の斜めFourier試験から周期適合とセル平均の扱いを再利用し、refinementは含めない。</p>
<h2>2. 幾何と線形参照</h2><p>長方形の箱は L=(√14, √14/2, √14/3)、整数Fourier番号は(1,1,1)。したがって物理的な波数は k=2π(1,2,3)/√14、|k|=2πで、既存1D試験と同じ波長・理論固有振動数を保つ。各軸のセル数は (N₁,N₁/2,N₁/3) として立方セルにする。波方向の実効セル数は Nλ=N₁/√14。</p>
<div class="eq">eₖ=(1,2,3)/√14, &nbsp; eₜ=(1,1,−1)/√3, &nbsp; eₐ=eₖ×eₜ=(−5,4,−1)/√42;<br>B₀=B∥eₖ+B⊥eₜ, &nbsp; B∥=B⊥, &nbsp; ∠(B₀,k)=45°.</div>
<p>独立のAppendix B 8変数行列から複素固有値 s=−iω と固有ベクトルを求め、速度・磁場の摂動をこの直交基底でCartesian成分へ回転する。平衡は一様静止、光学的に厚いFLD極限で、熱交換・輻射圧仕事・拡散を含む。Alfvénは横偏波で密度と輻射エネルギーの一次摂動を持たず、理論的な輻射減衰はゼロ。</p>
<p>線形化は静止した一様熱平衡のまわりで行う。下式で G はgas–radiation交換、D=c/(3κᵣρ₀)は厚い極限のFLD拡散係数である。磁場は4πを吸収した単位を使用する。</p>
<div class="eq">∂ₜδρ = −iρ₀ k·δv<br>
ρ₀∂ₜδv = −ik(δp+δEᵣ/3) + i[(B₀·k)δB−(B₀·δB)k]<br>
∂ₜδB = i[(B₀·k)δv−(k·δv)B₀], &nbsp; k·δB=0<br>
∂ₜδp = −iγp₀ k·δv +(γ−1)G<br>
∂ₜδEᵣ = −i(4Eᵣ₀/3) k·δv −G−D|k|²δEᵣ<br>
G = cκₚρ₀[δEᵣ−4Eᵣ₀(δp/p₀−δρ/ρ₀)]</div>
<p>この系を波方向基底(eₖ,eₜ,eₐ)に写すと、fast/slow・熱modeの6変数とAlfvénの2変数に分かれる。等方的な厚いFLD closureのため、同じ|k|と∠(B₀,k)を保つ座標回転では固有値は変わらない。mixed-frame項を有効にした実装と、この静止一様背景の線形行列との対応は既存WOR-214で確認済み。斜め3D版では固有ベクトルのCartesian成分と3方向の離散更新を新たに検査する。</p><table><tr><th>mode</th><th>ωᵣ [s⁻¹]</th><th>物理減衰率 Γ [s⁻¹]</th></tr>
<tr><td>weak fast</td><td>2.45528×10⁻⁵</td><td>4.10666×10⁻⁷</td></tr>
<tr><td>weak slow</td><td>1.01617×10⁻⁵</td><td>7.05868×10⁻⁸</td></tr>
<tr><td>strong fast</td><td>3.30517×10⁻⁵</td><td>3.50913×10⁻⁶</td></tr>
<tr><td>strong slow</td><td>1.19404×10⁻⁵</td><td>1.27523×10⁻⁷</td></tr>
<tr><td>Alfvén（両背景）</td><td>1.32737×10⁻⁵</td><td>0</td></tr></table>
<p>上表は文献Tables 2–3の丸め値。計算・図には独立8変数行列から再計算した丸め前の固有値を使う。</p>

{fig('figure_1_geometry','Figure 1. 波数、背景磁場、磁気圧縮偏波とAlfvén偏波の方向。')}{fig('figure_1b_3d_slices','Figure 1b. strong fastの3D場のx₁–x₂およびx₁–x₃断面。各方向への斜め伝播と線形理論との差を示す。')}
<h2>3. 物理条件・初期条件と測定</h2>
<table><tr><th>背景量</th><th>weak radiation</th><th>strong radiation</th></tr>
<tr><td>密度 ρ₀ [g cm⁻³]</td><td>3.216×10⁻⁹</td><td>同左</td></tr>
<tr><td>ガス圧 p₀ [dyn cm⁻²]</td><td>1.734×10⁴</td><td>4.335×10⁴</td></tr>
<tr><td>輻射エネルギー Eᵣ₀ [erg cm⁻³]</td><td>8.60834×10³</td><td>3.3626331×10⁵</td></tr>
<tr><td>Pᵣ/Pgas = Eᵣ/(3p)</td><td>0.1655</td><td>2.585</td></tr>
<tr><td>元の波方向・面内磁場 [G]</td><td>330.14, 330.14</td><td>同左</td></tr>
<tr><td>plasma β = 8πp/B²</td><td>約2.00</td><td>約5.00</td></tr>
<tr><td>Alfvén速度 vₐ [cm s⁻¹]</td><td>2.32×10⁶</td><td>同左</td></tr>
<tr><td>gas断熱音速 cₛ [cm s⁻¹]</td><td>3.00×10⁶</td><td>4.74×10⁶</td></tr>
<tr><td>輻射圧を含むhyperbolic音速 [cm s⁻¹]</td><td>3.19×10⁶</td><td>8.30×10⁶</td></tr>
<tr><td>κₚ=κᵣ [cm² g⁻¹]</td><td>0.4</td><td>同左</td></tr>
<tr><td>1波長の光学的厚さ κᵣρ₀λ</td><td>1000</td><td>同左</td></tr></table>
<table><tr><th>N₁</th><th>3D grid</th><th>総セル数</th><th>1波長あたりの実効セル数 Nλ</th></tr>
{gridrows}</table>
<p>波長は λ=1000/(κᵣρ₀) をcode長さ1とし、両条件で同じ|k|を使う。表のhyperbolic音速はsqrt[(γp+4Eᵣ/9)/ρ]で、交換・拡散を含む実際の複素固有値から測った位相速度とは区別する。背景Bは波方向とその面内直交方向にそれぞれ上表の値を持つように回転する。全方向周期境界。MeshBlockはN₁=48で8³、96–384で16³、768で32³、1536で64³とする。後者２つは事前に小規模pilotで比較した。RK2輸送、空間2次再構成、HLLD-FLD、mixed-frame on、NewtonとFGMRESの相対許容誤差は各10⁻⁸。標準CFLは0.2で、時間次数の検査には0.1と0.05も用いる。</p>
<p>各物理量を Re[ε q̂ exp(i k·x)] で初期化し、ε=10⁻⁵を標準とする。面磁場は平面波の<strong>面平均</strong>で与え、離散divBが丸め誤差で消える。保存量と輻射エネルギーにはセル平均のsinc因子を掛ける。strong fastのN₁=48 pilotではε=10⁻⁵と10⁻⁶の減衰率の相対差が約8.5×10⁻⁷であり、有限振幅の影響はこの試験の格子誤差より十分小さい。3D Fourier係数を履歴へ出力し、密度（Alfvénは横運動量）の係数から log振幅の傾きと位相の傾きを求める。</p>
<div class="eq">q̂(t)/q̂(0)=exp[−Γt−iωᵣt], &nbsp; Γ=−Re(s), &nbsp; cph=ωᵣ/|k|;<br>ΔΓ=Γnum−Γlin, &nbsp; Δω=ωnum−ωlin.</div>
<p>原論文は境界駆動・空間減衰（実ω、複素k）。本試験は周期初期値・時間減衰（実k、複素ω）であり、原論文の空間減衰長を同じ数値として比較しない。連続駆動と流入境界の影響を除き、1つの固有modeの時間発展を直接測れる。</p>
<h2>4. 空間分布とFourier時系列</h2>{fig('figure_2_profiles','Figure 2. fast/slowの密度・輻射エネルギー分布。灰点線の初期profileは固定し、最終時刻の線形参照と数値解を重ねる。')}{fig('figure_3_alfven_profile','Figure 3. Alfvén横速度・横磁場の初期、理論最終、数値最終profile。')}{fig('figure_4_fourier_time','Figure 4. fast/slowのFourier振幅（片対数）と理論位相からのずれ（片対数）。')}
<h2>5. 位相速度と減衰率</h2><table><tr><th>条件</th><th>N₁</th><th>Γnum / Γlin</th><th>減衰率相対誤差</th><th>周波数相対誤差</th><th>平均Δt</th></tr>{tr}</table>
{extension_note}
<p>32³の立方箱pilotは実効解像度が低く、物理減衰に比べて数値減衰が大きかった。主張に用いるのは長方形箱の収束系列。位相誤差と減衰誤差は別々に表示する。Alfvénの減衰率は理論値が0なので、相対減衰率は定義せず、振幅の1からのずれと位相誤差を示す。</p>
<p>標準CFLのN₁=192→384における減衰率誤差の見かけの次数は、strong/weakのfast/slowで約1.05–1.34である。固定CFLではΔtも格子幅に比例するので、これは時間1次の誤差が残る場合と整合する。空間だけの次数として解釈しない。</p>
{fig('figure_5_convergence','Figure 5. 標準CFL系列の減衰率・周波数誤差。ここでの傾きは時間誤差と空間誤差を含む。')}{fig('figure_6_alfven_control','Figure 6. Alfvénの1周期後の相対振幅ずれと位相誤差。')}{fig('figure_6b_alfven_time','Figure 6b. Alfvénの振幅の1からのずれと位相誤差の時間発展。')}
<p>AlfvénのN₁=192→384では、1周期後の振幅偏差は約3.05次、位相誤差は約1.92次で減る。輻射の一次摂動と物理的な輻射減衰がないため、振幅偏差は数値的な散逸である。位相の2次は3D輸送・CTの空間精度と整合する。振幅と位相は複素固有値の別成分であり、観測される次数が異なってよい。</p>
<h2>6. 時間1次と空間2次をどう分けるか</h2><p>陽的RK2輸送に対し、全step後のFLD陰的更新には後退Euler型の時間誤差がある。固定CFLでは Δt∝Δx となるため、減衰率誤差の見かけの傾きは空間次数だけを示さない。同じN₁でCFLを0.2,0.1,0.05へ変え、実際の平均Δtを確認して Γnum(Δt)=Γ₀+aΔt+… を検査する。各N₁の時間外挿Γ₀を独立の線形Γと比較する。</p><div class="eq">誤差の先頭項: e ≃ aΔt + bh² + …, &nbsp; Δt ≃ CFL·h/v<br>
固定CFL: e ≃ a' N₁⁻¹ + b' N₁⁻²; &nbsp; CFL∝N₁⁻¹: e ≃ (a''+b')N₁⁻²<br>
連続拡散固有値: −D|k|²<br>
3D中心差分のFourier固有値: −DΣᵢ[2sin(kᵢh/2)/h]² = −D|k|² +(Dh²/12)Σᵢkᵢ⁴ + O(h⁴)<br>
後退Eulerの実効固有値: (1/Δt) log[(1−Δt s)⁻¹] = s +(Δt/2)s² + O(Δt²)</div>
<p>最初の式はFLD拡散の空間誤差が滑らかな波で2次になる理由を示す。後退Eulerの式は時間1次の項が残る理由を示す。実際のRMHD更新は輸送・熱交換・拡散の結合とCTを含むため、これらの係数や符号をそのまま全体の誤差へ当てはめない。初期磁場を面平均してセル中心へ戻す際の固有ベクトルのずれもO(h²)であり、Figure 8で実測する。</p>
{fig('figure_7_time_space_orders','Figure 7. 固定格子でのΔt依存性と、時間外挿後の減衰率誤差。2点だけの外挿は時間次数の実証に使わない。')}
{fig('figure_7b_phase_spatial','Figure 7b. 時間外挿後の位相周波数誤差。減衰率だけに依存しない空間収束性の確認。')}<p>fastの粗い格子では位相誤差が単調に減らない。誤差項の相殺または前漸近域の可能性があるため、N₁=48を含む単一のべき乗fitで位相の形式次数を決めない。</p>
{fig('paper_candidate_3d_magnetosonic_orders','高解像度の論文候補：左はN₁=768を固定した4つのfast/slow減衰率の時間誤差、右は時間外挿後の空間残差。右の白抜き記号は2つの時間刻みだけによる外挿を示す。')}
<table><tr><th>mode</th><th>固定N₁</th><th>実測時間次数</th><th>Δt点数</th></tr>{time_order_rows}</table>
<table><tr><th>mode</th><th>時間外挿のN₁</th><th>空間誤差の見かけの次数</th><th>最高N₁の外挿誤差</th></tr>{orderrows}</table>
<p>最優先のstrong fastでは、N₁=192→384の時間外挿後に減衰率相対誤差が0.505%→0.0928%（約2.44次）、位相周波数相対誤差が0.0549%→0.0155%（約1.83次）に減った。N₁=384の外挿はCFL 0.2と0.05の<strong>2点</strong>からの直線外挿であり、その格子だけで時間次数を再測定したものではない。時間1次はN₁=48,96,192で各3点から独立に検査した。</p>
<p>上表の減衰率残差は粗い格子を含めると約3次に見える。これは<strong>空間離散化全体が3次になった証拠ではない</strong>。減衰率は複素固有値の実部という一つの観測量で、2次の複数の誤差項が相殺されたり、前漸近域の格子が傾きを変えたりする。位相と固有ベクトルの混入量も併せて確認し、2次の形式精度を超える主張はしない。</p>
<p class="warn">時間1次の判定には固定N₁で少なくとも3つの実測Δtが必要。空間2次の判定には複数N₁の時間外挿値に加え、線形領域、初期化誤差、solver許容誤差が十分小さいことを確認する。標準CFL系列のN⁻²や、CFL∝N⁻¹系列のN⁻²だけでは両者を分離できない。</p>
{fig('figure_8_mode_purity','Figure 8. 初期Fourier係数を8固有modeに分解した混入量。面磁場のCT整合性と初期単一modeの純度を示す。')}<p>4つのmagnetosonic modeで、初期の不要mode混入量はN₁=192から384へ約1/4になった。これは斜め3Dセル・面平均初期化の2次収束を直接確認する。ただし初期化だけの検査なので、時間発展後の複素固有値誤差の次数とは区別する。</p>
<h2>7. 保存性・再現性・制約</h2><p>標準CFL主系列の最大値：質量相対drift <strong>{fmt(quality['mass_drift'])}</strong>、全エネルギー相対drift <strong>{fmt(quality['total_energy_drift'])}</strong>、|divB|最大 <strong>{fmt(quality['divb_max'])}</strong>、FGMRES相対残差最大 <strong>{fmt(quality['fgmres_max_relative_residual'])}</strong>、Newton失敗 <strong>{failed}</strong>件。divBは面磁場の差分をセル幅で割ったcode単位で、格子幅を含む値である。</p>
<table><tr><th>条件</th><th>N₁</th><th>質量drift</th><th>全E drift</th><th>|divB| max</th><th>Newton失敗</th><th>FGMRES残差max</th></tr>{qualityrows}</table>
<p>各runのCSVには質量・全エネルギーのdrift、divB、Newton収束数、FGMRES最大相対残差、実測平均Δtを保存する。<a href="summary.csv">全run集計CSV</a>、<a href="mode_purity.csv">初期mode純度CSV</a>、<a href="time_extrapolated.csv">時間外挿CSV</a>、<a href="compact_analysis_data.tar.gz">入力・Fourier履歴・profileの小容量archive</a>を本HTMLと同じフォルダに置く。raw HDF、履歴、全rankログ、Slurm会計、入力、source/binary/input SHAはXDのrunディレクトリに残す。粗いpilotでは固有modeの離散化による混入と数値拡散が大きいため、最終結論は高解像度の結果で判断する。</p>
<p>N₁=192、CFL 0.05の一部はdebugの15分枠に収まらないと判明し、中止して同じ入力をtestキューで完走した。Athena++のHSTが中止runの行へ追記されたため、解析は時刻が0に戻る最後の連続区間だけを採用した。<code>summary.csv</code>の<code>prior_history_rows</code>に除外行数を残す。中止runのraw HSTとSlurm記録も保存し、結果に混ぜていない。</p>
<p>XD raw: <code>/work/mizutaniks/wor214_oblique3d_20261221/runs/</code><br>解析CSV・図・HTML: <code>{esc(a.out)}</code><br>独立線形参照: <code>../wor214_narechania_20261211/narechania_reference.py</code>。計算は検証専用PGenと独立worktreeで行い、production solver・default・論文TeXを変更していない。</p>
<table><tr><th>provenance</th><th>値</th></tr><tr><td>論文固定FLD source commit</td><td>54494e9ee31c8abf87e2a7b9429748516383dd5d</td></tr><tr><td>論文固定FLD src tree</td><td>62db17d416cd7f2e733b134d95f939a7c33746cf</td></tr><tr><td>3D検証PGen SHA256</td><td>db55cf363bde6a330bea97d7d57b0196c984bfc55fa2700795c56ca801935b70</td></tr><tr><td>XD binary SHA256</td><td>4e2c4e844ac463d3ca813aa6312b46549b5e32c73e1ea43449ebead393d4d539</td></tr></table>
<p>継承元にあった無関係のstage_diagnostics guard差分は、論文固定commitとの同一PGen・同一toolchain比較でbinary SHAと履歴が一致し、初期/最終HDF配列もbitwise一致した。詳細は <code>PINNED_SOURCE_PARITY.md</code>。</p>
<h2>8. 論文への候補</h2><p>{paper_note} 3D固有の確認として、2方向の断面図（Figure 1b）と初期mode混入の収束（Figure 8）を補助図にできる。最終的な採用・組み合わせは著者と共同研究者の判断に委ねる。</p>
{paper_fig}
</body></html>'''
    a.out.mkdir(parents=True,exist_ok=True)
    dest=a.out/'WOR214_3D_oblique_RMHD_wave_report.html';dest.write_text(body)
    print(dest)
if __name__=='__main__':main()
