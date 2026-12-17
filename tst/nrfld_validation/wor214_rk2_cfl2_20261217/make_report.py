#!/usr/bin/env python3
"""Build a self-contained Japanese HTML note from the completed CFL series."""
import base64
import csv
import html
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE/'cfl2_comparison.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==32


def series(case,mode,label):
    rr=[r for r in rows if r['case']==case and r['mode']==mode and
        (r['source_series']==label or
         (label=='reduced' and r['source_series']=='reduced_reused'))]
    rr.sort(key=lambda r:int(r['nx']))
    assert [int(r['nx']) for r in rr]==[64,128,256,512]
    return rr


def slope(rr,field):
    n=np.array([int(r['nx']) for r in rr],float)
    y=np.abs(np.array([float(r[field]) for r in rr]))
    return -np.polyfit(np.log(n),np.log(y),1)[0]


def img(stem,alt):
    data=base64.b64encode((HERE/f'{stem}.png').read_bytes()).decode('ascii')
    return f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(alt)}"></figure>'


body=[]
body.append('<h1>WOR-214: CFLを解像度とともに下げたRK2磁気音波検証</h1>')
body.append('<p class="lede">周期境界の純固有mode試験。Nを2倍にするたびCFLを半分にし、実測時間刻みを約4分の1にした。N=64は既存RK2結果を再利用した。</p>')
body.append('<h2>なぜこの系列を試すか</h2>')
body.append('<p>通常のCFL一定系列ではΔt∝N<sup>−1</sup>であり、全dt陰的FLD更新・分割に由来する1次時間誤差があれば、空間2次の項より遅く減る。減衰率誤差を概念的に <code>Γnum−Γtheory ≈ Ct Δt + Cx N⁻²</code> と書くと、今回のCFL∝N<sup>−1</sup>ではΔt∝N<sup>−2</sup>となり、両leading termsが2次になる。これは観測傾きの予測であり、係数を独立に決定するものではない。</p>')
body.append('<p>線形模式系dq/dt=(H+S)qで、陽的RK2波動部をH、後退Euler型FLD部をSとすると、1ステップの積は <code>(I−ΔtS)⁻¹R₂(ΔtH)</code>。厳密な<code>exp[Δt(H+S)]</code>との差の2次項は <code>Δt²{S²+[S,H]}/2</code> となる。S²が陰的更新の時間誤差、交換子が分割誤差を示す。局所2次誤差が同じ時刻まで蓄積すると1次になり得る。実際のAthena++の離散演算子をこの式と同一視せず、観測傾きの仕組みを説明する模式式として用いる。</p>')
body.append('<p>弱/強輻射 × fast/slowの4条件を対象とした。Alfvénの輻射交換・拡散は線形次数で分離し、既存CFL一定RK2系列の複素Fourier誤差が約2次なので再計算していない。</p>')
body.append('<h2>計算条件</h2>')
body.append('<table><tr><th>N</th><th>CFL</th><th>入力dt上限</th><th>新規計算</th></tr>')
for n,cfl,cap,new in [(64,.2,.002,'既存RK2を再利用'),(128,.1,.001,'4 mode'),(256,.05,.0005,'4 mode'),(512,.025,.00025,'4 mode')]:
    body.append(f'<tr><td>{n}</td><td>{cfl:g}</td><td>{cap:g}</td><td>{new}</td></tr>')
body.append('</table><p>各新規入力は対応する既存RK2入力の<code>cfl_number</code>を変更した。strong slow N=512の初回はcycle上限<code>nlim=100000</code>に達して時刻tlimより前に停止したため、再実行では停止上限だけ200000へ上げた。固定solver・PGen・振幅・境界条件・出力時刻・Newton/FGMRES閾値は共通である。失敗runのログと部分HDFも保存した。</p>')
body.append('<h2>実測dtと収束性</h2>')
body.append(img('figure_cfl2_actual_dt','実測平均時間刻みと空間解像度'))
body.append('<table><tr><th>背景・mode</th><th>平均dt: N64 / 128 / 256 / 512</th><th>隣接Nでのdt比</th></tr>')
for case in ('strong','weak'):
    for mode in ('fast','slow'):
        b=series(case,mode,'reduced')
        dt=[float(r['mean_dt_code']) for r in b]
        body.append(f'<tr><td>{case} {mode}</td><td>{" / ".join(f"{x:.6g}" for x in dt)}</td><td>{" / ".join(f"{dt[i]/dt[i+1]:.3f}" for i in range(3))}</td></tr>')
body.append('</table>')
body.append(img('figure_cfl2_damping','4 modeの減衰率超過と解像度'))
body.append('<p>縦軸は <code>100(Γnum/Γtheory−1)</code> [%]。Γnumは密度Fourier振幅のlogを1周期で直線fitした値。破線はN=64の値に合わせたN<sup>−1</sup>、N<sup>−2</sup>ガイドであり、形式精度の証明ではない。</p>')
body.append('<p>既存のstrong fast固定N時間刻み対照から、相対誤差Eのdtに対する2点傾きはN=64で54.566、N=512で54.514（code timeの逆数）。N=512の既存2点だけから低CFL runの平均dtに外挿した予測誤差は0.117612%、新runの実測は0.117706%で、差は0.000094 percentage pointsだった。ほぼ同じ時間誤差係数と外挿の一致は、CFL一定系列の約1次傾きが時間刻みに強く支配されるという解釈を支持する。2点外挿の切片は純粋な空間誤差と断定しない。</p>')
body.append('<table><tr><th>背景・mode</th><th>標準CFL N64→512 [%]</th><th>標準傾き</th><th>低CFL N64→512 [%]</th><th>低CFL傾き</th></tr>')
for case in ('strong','weak'):
    for mode in ('fast','slow'):
        a=series(case,mode,'standard');b=series(case,mode,'reduced')
        ea=[100*float(r['gamma_relative_error']) for r in a]
        eb=[100*float(r['gamma_relative_error']) for r in b]
        body.append(f'<tr><td>{case} {mode}</td><td>{ea[0]:.4f} → {ea[-1]:.4f}</td><td>N<sup>−{slope(a,"gamma_relative_error"):.2f}</sup></td><td>{eb[0]:.4f} → {eb[-1]:.4f}</td><td>N<sup>−{slope(b,"gamma_relative_error"):.2f}</sup></td></tr>')
body.append('</table>')
body.append('<h2>位相速度と品質指標</h2>')
body.append(img('figure_cfl2_phase','4 modeの位相速度誤差と解像度'))
body.append('<table><tr><th>背景・mode</th><th>低CFL位相速度誤差の観測傾き</th><th>N=512の絶対相対誤差</th></tr>')
for case in ('strong','weak'):
    for mode in ('fast','slow'):
        b=series(case,mode,'reduced')
        body.append(f'<tr><td>{case} {mode}</td><td>N<sup>−{slope(b,"phase_speed_relative_error"):.2f}</sup></td><td>{abs(float(b[-1]["phase_speed_relative_error"])):.4g}</td></tr>')
body.append('</table>')
new=[r for r in rows if r['source_series']=='reduced']
fmt=lambda x:f'{x:.3g}'
mass=max(abs(float(r['mass_relative_drift'])) for r in new)
energy=max(abs(float(r['total_energy_relative_drift'])) for r in new)
divb=max(abs(float(r['max_divB'])) for r in new)
eig=max(abs(float(r['eigenvector_relative_error_initial'])) for r in new)
newton=sum(int(float(r['nonconverged_newton'])) for r in new)
fgmres=max(abs(float(r['max_fgmres_relative_residual'])) for r in new)
body.append(f'<p>新規12 runの初期固有ベクトル相対誤差最大 {fmt(eig)}、質量drift絶対値最大 {fmt(mass)}、全エネルギーdrift最大 {fmt(energy)}、max|divB| {fmt(divb)}。Newton非収束 {newton} 件、FGMRES最大相対残差 {fmt(fgmres)}。runごとの値はCSVに保存した。</p>')
body.append('<h2>解釈と制約</h2>')
body.append('<p>低CFL系列で約2次の減少が見えても、空間誤差と時間誤差の係数は個別には決まらない。固定Nでdtを下げた既存対照と合わせて、通常CFL系列の約1次減少に時間離散化が強く寄与する、と読む。純粋な空間2次の検証を主張する場合には、各Nでさらに十分小さなdtの系列が必要である。</p>')
body.append('<p>本試験は実kを固定した周期境界の時間減衰（複素ω）を測る。Narechania et al.の境界駆動による空間減衰（複素k）と同じ測定量ではない。</p>')
body.append('<h2>再現と所在</h2>')
body.append('<p>固定solver commit <code>54494e9ee31c8abf87e2a7b9429748516383dd5d</code>、binary SHA256 <code>406d35c718a952a4300e3d5f38a24645a9bb59947397e45ea0</code>。run別SHAとSlurm job IDは<code>run_manifest.json</code>、全32行の比較は<code>cfl2_comparison.csv</code>、raw HDF/input/logは<code>/home/kosuke/simulation/wor214_rk2_cfl2_runs_20261217/</code>。再生成手順はREADMEにある。</p>')

css='''body{font-family:"Noto Sans CJK JP","Noto Sans JP",sans-serif;color:#203042;background:#f7f9fb;margin:0}main{max-width:1000px;margin:0 auto;padding:42px 54px;background:white;line-height:1.8}h1{font-size:26px;line-height:1.35;color:#143653}h2{font-size:19px;border-bottom:2px solid #2f6f9f;padding-bottom:5px;margin-top:38px;color:#184e75}.lede{font-size:16px;border-left:4px solid #0072b2;padding-left:14px}p{font-size:14px}table{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}th,td{border-bottom:1px solid #d9e1e8;padding:7px 10px;text-align:left}th{background:#eaf2f8}figure{margin:20px 0}img{width:100%;height:auto}code{background:#edf2f6;padding:1px 4px;border-radius:3px}'''
doc='<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WOR-214 RK2 CFL convergence</title><style>'+css+'</style></head><body><main>'+''.join(body)+'</main></body></html>'
(HERE/'WOR214_RK2_CFL2_report.html').write_text(doc)
print('Wrote self-contained HTML report')
