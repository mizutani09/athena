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
    mainrows=[r for r in summary if r['run']==f"rect_{r['case']}_{r['mode']}_n{r['n']}_cfl0.2"]
    high=max([int(r['n']) for r in mainrows if r['case']=='strong' and r['mode']=='fast'] or [0])
    tr=''
    for case,mode in MODES:
        vals=sorted((r for r in mainrows if r['case']==case and r['mode']==mode),key=lambda x:int(x['n']))
        if not vals:continue
        r=vals[-1]
        if mode=='alfven':
            damping='理論0; 数値 '+fmt(r['gamma_num']);error='—'
        else:
            damping=fmt(r['gamma_num'])+' / '+fmt(r['gamma_ref']);error=fmt(100*float(r['gamma_rel_error']),'.2f')+'%'
        tr+=f"<tr><td>{case} {mode}</td><td>{r['n']}</td><td>{damping}</td><td>{error}</td><td>{fmt(100*float(r['omega_rel_error']),'.2f')}%</td><td>{fmt(r['mean_dt'])}</td></tr>"
    orderrows=''
    for case,mode in MODES[:4]:
        vals=sorted((r for r in fits if r['case']==case and r['mode']==mode),key=lambda x:int(x['n']))
        if len(vals)<2:continue
        n=np.array([int(r['n']) for r in vals]);err=np.array([abs(float(r['dt0_relative_error'])) for r in vals]);
        keep=(err>0)
        order=-np.polyfit(np.log(n[keep]),np.log(err[keep]),1)[0] if keep.sum()>=2 else float('nan')
        orderrows+=f'<tr><td>{case} {mode}</td><td>{", ".join(map(str,n))}</td><td>{fmt(order,".2f")}</td><td>{fmt(err[-1],".3g")}</td></tr>'
    fig=lambda name,cap:image(a.out,name,cap)
    body=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>WOR-214 3D斜め伝播 RMHD wave</title>
<style>body{{font-family:"Noto Sans JP","Yu Gothic","DejaVu Sans",sans-serif;max-width:1150px;margin:2.2rem auto;padding:0 1.3rem;color:#17212b;line-height:1.72}}h1{{font-size:1.9rem}}h2{{margin-top:2.4rem;border-bottom:2px solid #dae4ed;padding-bottom:.25rem}}.lead{{font-size:1.08rem;color:#35475a}}.note{{background:#edf4f9;border-left:4px solid #0072B2;padding:.8rem 1rem}}.warn{{background:#fff3e6;border-left:4px solid #D55E00;padding:.8rem 1rem}}figure{{margin:1.2rem 0 2rem}}figure img{{width:100%;max-width:1040px;height:auto;border:1px solid #e7edf2}}figcaption{{font-size:.88rem;color:#425469}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}td,th{{border-bottom:1px solid #dce4ea;padding:.35rem .5rem;text-align:right}}td:first-child,th:first-child{{text-align:left}}.eq{{font-family:"STIX Two Math","Cambria Math",serif;display:block;background:#f5f8fb;padding:.8rem 1rem;overflow-x:auto}}code{{background:#f2f5f7;padding:.1em .25em}}a{{color:#00639c}}</style></head><body>
<h1>WOR-214：3D斜め伝播 Radiative MHD wave 検証</h1>
<p class="lead">Narechania et al. (2025)の強輻射・弱輻射パラメータで、fast/slow各2条件とAlfvén対照を、一様な3D周期箱で独立線形固有modeとして励起する。高解像度の試験と時間・空間誤差の分離を目的とする。</p>
<p class="note">この報告は得られたrunを自動集計する。現在、主系列の最大完了解像度は <strong>N₁={high}</strong>。表の値と図は完了した計算だけを含む。論文への採用は著者判断。</p>
<h2>1. なぜ3Dで試すか</h2><p>既存WOR-214は波がx₁方向だけに変化するため、磁場は斜めでも空間微分は1方向だった。ここでは<strong>波の位相がx₁,x₂,x₃すべてで変化</strong>し、流体輸送、CT磁場更新、FLD拡散の3方向を同時に確認する。WOR-216の斜めFourier試験から周期適合とセル平均の扱いを再利用し、refinementは含めない。</p>
<h2>2. 幾何と線形参照</h2><p>長方形の箱は L=(√14, √14/2, √14/3)、整数Fourier番号は(1,1,1)。したがって物理的な波数は k=2π(1,2,3)/√14、|k|=2πで、既存1D試験と同じ波長・理論固有振動数を保つ。各軸のセル数は (N₁,N₁/2,N₁/3) として立方セルにする。波方向の実効セル数は Nλ=N₁/√14。</p>
<div class="eq">eₖ=(1,2,3)/√14, &nbsp; eₜ=(1,1,−1)/√3, &nbsp; eₐ=eₖ×eₜ=(−5,4,−1)/√42;<br>B₀=B∥eₖ+B⊥eₜ, &nbsp; B∥=B⊥, &nbsp; ∠(B₀,k)=45°.</div>
<p>独立のAppendix B 8変数行列から複素固有値 s=−iω と固有ベクトルを求め、速度・磁場の摂動をこの直交基底でCartesian成分へ回転する。平衡は一様静止、光学的に厚いFLD極限で、熱交換・輻射圧仕事・拡散を含む。Alfvénは横偏波で密度と輻射エネルギーの一次摂動を持たず、理論的な輻射減衰はゼロ。</p>
{fig('figure_1_geometry','Figure 1. 波数、背景磁場、磁気圧縮偏波とAlfvén偏波の方向。')}
<h2>3. 初期条件と測定</h2><p>各物理量を Re[ε q̂ exp(i k·x)] で初期化し、ε=10⁻⁵を標準とする。面磁場は平面波の<strong>面平均</strong>で与え、離散divBが丸め誤差で消える。保存量と輻射エネルギーにはセル平均のsinc因子を掛ける。3D Fourier係数を履歴へ出力し、密度（Alfvénは横運動量）の係数から log振幅の傾きと位相の傾きを求める。</p>
<div class="eq">q̂(t)/q̂(0)=exp[−Γt−iωᵣt], &nbsp; Γ=−Re(s), &nbsp; cph=ωᵣ/|k|;<br>ΔΓ=Γnum−Γlin, &nbsp; Δω=ωnum−ωlin.</div>
<p>原論文は境界駆動・空間減衰（実ω、複素k）。本試験は周期初期値・時間減衰（実k、複素ω）であり、原論文の空間減衰長を同じ数値として比較しない。連続駆動と流入境界の影響を除き、1つの固有modeの時間発展を直接測れる。</p>
<h2>4. 空間分布とFourier時系列</h2>{fig('figure_2_profiles','Figure 2. fast/slowの密度・輻射エネルギー分布。灰点線の初期profileは固定し、最終時刻の線形参照と数値解を重ねる。')}{fig('figure_3_alfven_profile','Figure 3. Alfvén横速度・横磁場の初期、理論最終、数値最終profile。')}{fig('figure_4_fourier_time','Figure 4. fast/slowのFourier振幅（片対数）と理論位相からのずれ（片対数）。')}
<h2>5. 位相速度と減衰率</h2><table><tr><th>条件</th><th>N₁</th><th>Γnum / Γlin</th><th>減衰率相対誤差</th><th>周波数相対誤差</th><th>平均Δt</th></tr>{tr}</table>
<p>32³の立方箱pilotは実効解像度が低く、物理減衰に比べて数値減衰が大きかった。主張に用いるのは長方形箱の収束系列。位相誤差と減衰誤差は別々に表示する。Alfvénの減衰率は理論値が0なので、相対減衰率は定義せず、振幅の1からのずれと位相誤差を示す。</p>
{fig('figure_5_convergence','Figure 5. 標準CFL系列の減衰率・周波数誤差。ここでの傾きは時間誤差と空間誤差を含む。')}{fig('figure_6_alfven_control','Figure 6. Alfvénの1周期後の相対振幅ずれと位相誤差。')}
<h2>6. 時間1次と空間2次をどう分けるか</h2><p>陽的RK2輸送に対し、全step後のFLD陰的更新には後退Euler型の時間誤差がある。固定CFLでは Δt∝Δx となるため、減衰率誤差の見かけの傾きは空間次数だけを示さない。同じN₁でCFLを0.2,0.1,0.05へ変え、実際の平均Δtを確認して Γnum(Δt)=Γ₀+aΔt+… を検査する。各N₁の時間外挿Γ₀を独立の線形Γと比較し、残差がN₁⁻²に近づくか評価する。</p>
{fig('figure_7_time_space_orders','Figure 7. 固定格子でのΔt依存性と、時間外挿後の空間誤差。2点だけの外挿は時間次数の実証に使わない。')}
<table><tr><th>mode</th><th>時間外挿のN₁</th><th>空間誤差の見かけの次数</th><th>最高N₁の外挿誤差</th></tr>{orderrows}</table>
<p class="warn">時間1次の判定には固定N₁で少なくとも3つの実測Δtが必要。空間2次の判定には複数N₁の時間外挿値に加え、線形領域、初期化誤差、solver許容誤差が十分小さいことを確認する。標準CFL系列のN⁻²や、CFL∝N⁻¹系列のN⁻²だけでは両者を分離できない。</p>
<h2>7. 保存性・再現性・制約</h2><p>各runのCSVには質量・全エネルギーのdrift、divB、Newton収束数、FGMRES最大相対残差、実測平均Δtを保存する。raw HDF、履歴、全rankログ、Slurm会計、入力、source/binary/input SHAはrunディレクトリに残す。粗いpilotでは固有modeの離散化による混入と数値拡散が大きいため、最終結論は高解像度の結果で判断する。</p>
<p>XD raw: <code>/work/mizutaniks/wor214_oblique3d_20261221/runs/</code><br>解析CSV・図・HTML: <code>{esc(a.out)}</code><br>独立線形参照: <code>../wor214_narechania_20261211/narechania_reference.py</code>。計算は検証専用PGenと独立worktreeで行い、production solver・default・論文TeXを変更していない。</p>
</body></html>'''
    a.out.mkdir(parents=True,exist_ok=True)
    dest=a.out/'WOR214_3D_oblique_RMHD_wave_report.html';dest.write_text(body)
    print(dest)
if __name__=='__main__':main()
