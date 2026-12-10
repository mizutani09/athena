#!/usr/bin/env python3
"""Build an offline, self-contained Japanese HTML report for WOR-216 rotations."""
from __future__ import annotations
import argparse
import base64
import csv
from html import escape
from pathlib import Path

HERE=Path(__file__).resolve().parent

def rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def img(path,caption):
    if not path.exists():return ''
    data=base64.b64encode(path.read_bytes()).decode('ascii')
    pdf=path.with_suffix('.pdf').name
    return f'<figure><img src="data:image/png;base64,{data}" alt="{escape(caption)}"><figcaption>{escape(caption)} · <a href="{escape(pdf)}">PDF</a></figcaption></figure>'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--orbits',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
    summary=rows(a.summary)
    orbits=rows(a.orbits) if a.orbits.exists() else []
    quality=rows(a.out.parent/'quality_gate.csv') if (a.out.parent/'quality_gate.csv').exists() else []
    orders=rows(a.out.parent/'convergence_orders.csv') if (a.out.parent/'convergence_orders.csv').exists() else []
    passed=sum(r['all_pass']=='True' for r in quality)
    nset=sorted(set(int(r['root_n']) for r in summary))
    counts={n:sum(int(r['root_n'])==n for r in summary) for n in nset}
    orientations=sorted({(tuple(int(r[f'mode_n{i}']) for i in (1,2,3)),
                          tuple(float(r[f'length{i}']) for i in (1,2,3)))
                         for r in summary if int(r['root_n'])==min(nset)})
    orientation_rows=[]
    for mode,box in orientations:
        angle='0°' if sum(v!=0 for v in mode)==1 else '29.745°'
        normalized=tuple(v/l for v,l in zip(mode,box))
        orientation_rows.append('<tr><td>'+escape(str(mode))+'</td><td>'+
            escape(str(box))+'</td><td>'+escape(str(tuple(round(v,6) for v in normalized)))+
            '</td><td>'+angle+'</td></tr>')
    max_energy=max(float(r['max_energy_relative_drift']) for r in summary)
    max_patch=max(float(r['max_patch_mismatch_over_DAk']) for r in summary if r['max_patch_mismatch_over_DAk'])
    max_overlap=max((float(r['max_rotated_field_difference']) for r in orbits),default=float('nan'))
    max_newton=max(int(r['max_newton_iterations']) for r in summary)
    max_linear=max(float(r['max_fgmres_relative_residual']) for r in summary)
    tables=[]
    for n in nset:
        for mode,box in (((1,0,0),(1.,1.,1.)),((1,1,0),(1.,1.75,1.))):
            for normal in (1,2,3):
                values={r['kind']:r for r in summary if int(r['root_n'])==n and int(r['slab_normal'])==normal
                        and tuple(int(r[f'mode_n{i}']) for i in (1,2,3))==mode
                        and tuple(float(r[f'length{i}']) for i in (1,2,3))==box}
                if normal!=1:
                    values['uniform']=next((r for r in summary if int(r['root_n'])==n
                        and r['kind']=='uniform'
                        and tuple(int(r[f'mode_n{i}']) for i in (1,2,3))==mode
                        and tuple(float(r[f'length{i}']) for i in (1,2,3))==box),None)
                if not all(values.get(k) for k in ('uniform','smr_on','smr_off')):continue
                u,on,off=(float(values[k]['L1']) for k in ('uniform','smr_on','smr_off'))
                wave='x方向 (n=1,0,0)' if mode==(1,0,0) else 'xからyへ29.745° (n=1,1,0; Lᵧ=1.75)'
                tables.append(f'<tr><td>{n}</td><td>{wave}</td><td>{"xyz"[normal-1]}</td>'
                              f'<td>{u:.3e}</td><td>{on:.3e}</td><td>{off:.3e}</td><td>{off/on:.2f}</td></tr>')
    font=base64.b64encode((HERE/'results/NotoSansJP-subset.woff2').read_bytes()).decode('ascii')
    font_license=escape((HERE/'results/NotoSansJP_OFL.txt').read_text())
    figdir=a.out.parent
    figures=''.join(img(figdir/name,caption) for name,caption in (
        ('rotated_spatial_error.png','同じ29.745°の波とSMR slabをx–y面からy–z面へ回した比較。最終Erとanalytic BE cell-averageからの符号付き誤差。赤は正、青は負で別々の対数カラーバーを使い、白は最大絶対誤差の10⁻⁶未満。破線は粗細界面。'),
        ('orientation_matrix.png','15方向×3種類のSMR界面法線：接線再構成ありの誤差と、なし／ありの誤差比。数値は対数。'),
        ('spatial_convergence.png','軸波と29.745°波を、法線が主方向・副方向・非変化方向の場合に分けて比較。uniformは同じ最細セル幅。pを2個示す場合はN=32→64、N=64→128の順。'),
        ('rotation_overlap.png','座標を置換・反射した同等な問題間の最終Er場の最大差。横位置を格子種別ごとにずらし、縦線は回転orbit間の範囲、数字はorbit数。判定値1e−12は図の上限より大きい。'),
        ('spurious_normal_flux.png','解析的法線fluxがゼロの対照。縦軸は実際の細分faceにおける法線flux絶対値の面積平均を、代表的な拡散flux D A |k|で割った値。これはfluxの精度であり、共有face両側の保存誤差ではない。')))
    counts_text=', '.join((f'N={n}: {counts[n]}/105' if n<128
                           else f'N=128: {counts[n]}代表条件') for n in nset)
    pending=('N=64の全方向とN=128の代表条件はXDで計算中。このページはN=32完了分の暫定版。'
             if max(nset)<128 else '')
    order_rows=''.join(f'<tr><td>{escape(r["angle_family"])}</td><td>{escape(r["slab_role"])}</td>'
                       f'<td>{escape(r["kind"])}</td><td>{r["root_n_1"]}→{r["root_n_2"]}</td>'
                       f'<td>{float(r["observed_order"]):.3f}</td></tr>' for r in orders)
    html=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WOR-216 · 15方向の回転対称性と固定SMR拡散</title><style>
@font-face{{font-family:WORJP;src:url(data:font/woff2;base64,{font}) format("woff2")}}
:root{{--ink:#172338;--sub:#516079;--line:#d7e0ea;--paper:#f5f8fc;--blue:#285a8e}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.7 WORJP,system-ui,sans-serif}}
header{{background:#142943;color:white;padding:2.4rem max(1rem,calc((100vw - 1120px)/2))}}header h1{{line-height:1.25}}
header p{{color:#dce8f4}}main{{max-width:1120px;margin:auto;padding:1.5rem 1rem 4rem}}
section{{background:white;border:1px solid var(--line);border-radius:12px;padding:1.25rem 1.5rem;margin:0 0 1.2rem}}
h2{{margin:.1rem 0 .7rem;font-size:1.4rem}}h3{{font-size:1.08rem}}p{{margin:.6rem 0}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:.7rem}}.card{{padding:.8rem;border:1px solid var(--line);border-radius:9px;background:#f9fbfe}}
.card b{{display:block;font-size:1.35rem;color:var(--blue)}}.card span{{font-size:.86rem;color:var(--sub)}}
figure{{margin:1.1rem 0;padding:.6rem;border:1px solid var(--line);border-radius:9px}}img{{display:block;width:100%;height:auto}}
figcaption{{font-size:.9rem;color:var(--sub);padding:.4rem}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:.5rem;border-bottom:1px solid var(--line);text-align:left}}thead th{{background:#edf3f9}}
td:nth-child(n+4){{font-family:monospace;text-align:right}}.scroll{{overflow:auto}}
code{{background:#eef2f7;padding:.1rem .3rem;border-radius:4px;overflow-wrap:anywhere}}a{{color:#1c5f98}}
.note{{background:#fff7e9;border-left:4px solid #e0a43a;padding:.6rem .9rem}}
@media(max-width:680px){{.grid{{grid-template-columns:1fr}}section{{padding:1rem}}}}
</style></head><body><header><small>WOR-216 · 追加Verification · 2026-12-10</small>
<h1>15方向の拡散と固定SMR界面の回転対称性</h1>
<p>約30°の波をx・y・zの各軸周りに配置し、粗細境界の法線もx・y・zへ回した。接線方向再構成の精度と、座標を回したときの数値的一致を調べる。</p></header><main>
<section><h2>測定の範囲</h2><div class="grid"><div class="card"><b>15方向</b><span>軸方向3＋主軸から他の2軸へ±29.745°の12方向</span></div>
<div class="card"><b>{escape(counts_text)}</b><span>各Nの完了条件。1方向あたりuniform 1＋SMR 6＝7。</span></div>
<div class="card"><b>{max_overlap:.2e}</b><span>座標置換・反射後の最大Er場差（解析済みorbit）</span></div></div>
<p>{escape(pending)}</p>
<p>数え方は、軸に沿う3方向に、主軸3通り×傾ける相手の軸2通り×符号±2通り＝12方向を足して15方向。各方向でuniform controlを1回、SMRは界面法線x/y/zの3通りについて接線再構成on/offの2通り、計6回。したがってroot N=32と64では各 <code>15×(1+3×2)=105</code> 条件。N=128は全105条件ではなく、空間収束と回転対称性を調べる代表15条件である。</p>
<p class="note">「ぴったり重なる」は、座標の入れ替え・反射で同一の波数、領域、SMR slab、最細セルを写せる組に対して判定する。軸方向と29.745°方向、また法線が主方向・副方向・非変化方向の場合は別の離散問題であり、誤差値が同一になる必要はない。</p></section>
<section><h2>計算設定</h2><p>初期値は <code>Er=1+0.05 cos(2π Σ nᵢ xᵢ/Lᵢ)</code> の厳密なセル平均。軸対照は <code>n=(1,0,0), L=(1,1,1)</code> とその座標置換。傾斜波は <code>n=(1,±1,0), L=(1,1.75,1)</code> とその座標置換・反射を用いる。波数の物理角は <code>atan(4/7)=29.744881°</code>。周期境界と立方セルを厳密に守れる有理近似である。</p>
<p>各SMR領域は法線方向の中央半分 <code>0.25L≤x_normal≤0.75L</code> を1段階refineし、横断面を全て覆う。uniform controlは同じ最細セル幅。root Nは単位長あたりのセル数で、長さ1.75方向には1.75Nセルを置く。立方MeshBlockはN≤64で8³、N=128で16³。</p>
<p>λ=1/3、opacity=4、一定密度、radiation-only、gas motion・thermal exchange・radiation force・mixed-frame termsは無効。全条件で固定Δt=0.00025を12 step、t=0.003。Newton–FGMRES+MG、非線形・線形許容値は1e−10。SMR on/offは接線再構成のruntime flagだけを変更し、自動retryは無効。</p>
<p>主参照解は <code>A_(j+1)=A_j/(1+D|k|²Δt_j)</code> と各方向の <code>sinc(π nᵢ Δxᵢ/Lᵢ)</code> の積を使う解析的backward-Eulerセル平均。誤差はleaf cell体積で重み付けする。D=0.06245676208333333。</p>
<details><summary>15方向の整数mode・領域長・物理波数（k/2π）</summary><div class="scroll"><table><thead><tr><th>整数mode n</th><th>領域長 L</th><th>k/2π</th><th>角度</th></tr></thead><tbody>{''.join(orientation_rows)}</tbody></table></div></details></section>
<section><h2>t=0.003はどの程度の時間か</h2>
<p>この問題は拡散modeであり、波が伝播して1周期を回る問題ではない。入力の長さ・密度・エネルギー単位から、コードの時間1単位は4000秒。したがって固定Δt=0.00025は1秒、12 step後のt=0.003は12秒に相当する。これは参照用の単位換算であり、実際の星や雲の進化時刻を表すものではない。</p>
<p>波全体の振幅がe分の1になる拡散時間は <code>τ_mode=1/(D|k|²)</code>。軸波では0.405565（約1622秒）、29.745°傾斜波では0.305734（約1223秒）。t=0.003はそれぞれ0.74%、0.98%の拡散時間で、backward-Euler参照解の振幅低下は約0.737%、0.976%。波の形がほぼ残る短い時刻で、粗細境界に生じる小さな空間誤差を測っている。</p>
<p>セル幅に対する拡散時間は <code>τ_cell=Δx²/D</code>、1 stepのdiffusion numberは <code>q=DΔt/Δx²</code>。同じ最細幅を持つuniformとSMRの比較で、root N=32/64/128に対応する最細セルのτ_cellは0.003909/0.000977/0.000244、qは0.064/0.256/1.023。よって全体の振幅は1%弱しか減らなくても、細かいセル幅では拡散が進む。長さ1の光横断時間は約0.000334（約1.33秒）だが、この計算はdiffusion方程式の検証であり光の輸送frontは追っていない。ガス運動と熱交換は無効で、それらの時間尺度は今回の解に入らない。</p>
<p>参照解は <code>∂ₜEᵣ=D∇²Eᵣ</code> のFourier mode <code>cos(k·x)</code> が、1 stepごとに <code>1/(1+D|k|²Δt)</code> 倍になることから求めた。保存された実際の時刻差を順に掛け、さらに各セルについて <code>Π sinc(kᵢΔxᵢ/2)</code> を掛けて厳密なcell averageにした。連続時間の指数減衰やcell-center値ではなく、この解析的backward-Euler cell averageと数値解を比較している。</p></section>
<section><h2>主要な図</h2>{figures}</section>
<section><h2>代表的な数値</h2><p>下表の波数ベクトルはx方向、またはxからy方向へ傾いた代表であり、z成分はゼロ。これは模様が空間的に変化する方向であり、波が移動する速度や方向ではない。法線x/y/zは粗細界面がそれぞれx/y/z方向を向く意味。各値はglobal volume-weighted absolute L1。off/onが1を超える場合、接線再構成により誤差が小さくなったことを示す。波が粗細面に垂直で接線勾配がゼロの場合、on/offが一致するのは期待される。</p><div class="scroll"><table><thead><tr><th>root N</th><th>波数の向き</th><th>界面法線</th><th>uniform</th><th>SMR on</th><th>SMR off</th><th>off/on</th></tr></thead><tbody>{''.join(tables)}</tbody></table></div></section>
<section><h2>収束次数</h2><p>各orbit内の方向を平均したglobal L1誤差から、隣接するroot解像度間の次数を算出した。N=128は代表方向のみのため、N=64→128の行は同じ物理設定の代表方向を選んで比較している。</p><div class="scroll"><table><thead><tr><th>波</th><th>slabの役割</th><th>格子</th><th>root N</th><th>観測次数 p</th></tr></thead><tbody>{order_rows}</tbody></table></div></section>
<section><h2>健全性と限界</h2><p>解析済み{len(summary)}条件中、数値品質判定は{passed}/{len(quality)}条件で合格。最大相対Er総量変動は {max_energy:.2e}、共有粗細face flux不一致をDA|k|で規格化した最大値は {max_patch:.2e}。最大Newton反復数は{max_newton}、最大FGMRES相対残差は{max_linear:.2e}。</p>
<p>判定値は、初期セル平均誤差 &lt;10⁻¹²、Er&gt;0、相対総Er変動 &lt;10⁻¹²、共有face flux不一致 &lt;10⁻¹¹、12/12 stepのNewton/FGMRES収束、対応する回転後の最大場差 &lt;10⁻¹²。空間収束次数は連続解ではなくBE参照解に対して測る。界面の位置が波に対して異なる役割の場合、誤差値自体の一致は要求しない。</p>
<p>接線方向勾配だけの対照では解析的法線fluxがゼロなので、signed net fluxではなく細分faceの面積平均|F_n|をDA|k|で規格化して比較する。解析fluxゼロで割る相対誤差は使わない。</p>
<p>N=64の代表的29.745°条件について8³と16³の立方MeshBlockを比較したところ、最終Er場の最大差は0.0だった。N=128で16³を用いることによる解の変更は、この同解像度対照では検出されなかった。</p>
<p>別枠の高波数整数mode (7,4,0)でもN=32の105条件を完走し、回転後の最大場差は1.89×10⁻¹⁵だった。ただしN=32ではこの波を十分に解像できないため、主たる空間精度評価には含めない。</p>
<p>この測定は固定SMRと一定係数の拡散を対象とする。論文Figureの採否は著者判断に委ね、production solverと論文TeXは変更していない。</p></section>
<section><h2>再現資料</h2><p>固定publication source <code>54494e9ee31c8abf87e2a7b9429748516383dd5d</code>、src tree <code>62db17d416cd7f2e733b134d95f939a7c33746cf</code>。今回のverification専用source commit <code>d9331f38614f123f88246ac4919e6206c7170ecb</code>、src tree <code>5845c84a1ec42680a3df930ef2ad202994a5846b</code>。変更はverification pgenと読み出し専用のface診断であり、production演算は不変。</p>
<p>各runの <code>input.used</code>、<code>command.json</code>、<code>run.log</code>、HDF、履歴、face logに入力・binary SHA・source SHA・solver状態を保存。local binary SHA <code>a494f6beec3ae212ee971984eda0c5ed45a69d4851d14ffb684b6152bc2f9647</code>、XD binary SHA <code>1a62404e8932666a50f38e4ba31354ef4e9f72682184999748c98626e860f698</code>。XD raw: <code>/work/mizutaniks/wor216_rotation_20261210/low_runs/</code>、local回収: <code>/home/kosuke/simulation/wor216_rotation_low_runs_20261210/xd_archived_runs/</code>。</p>
<p>解析は <code>analyze_rotation.py</code>、回転比較は <code>compare_rotations.py</code>、集計は <code>summarize_rotation.py</code>、作図は <code>plot_rotation.py</code>、HTML生成は <code>make_rotation_html.py</code>。数値表は <a href="summary.csv">summary.csv</a>、<a href="regional_errors.csv">regional_errors.csv</a>、<a href="rotation_pairs.csv">rotation_pairs.csv</a>、<a href="orbit_summary.csv">orbit_summary.csv</a>、<a href="on_off_comparisons.csv">on_off_comparisons.csv</a>、<a href="convergence_orders.csv">convergence_orders.csv</a>、<a href="quality_gate.csv">quality_gate.csv</a>。細分faceの生データはN=32の <a href="subface_flux.csv.gz">subface_flux.csv.gz</a>。</p><details><summary>埋め込みフォントのライセンス</summary><pre style="white-space:pre-wrap">{font_license}</pre></details></section></main></body></html>'''
    a.out.write_text(html)
    print(a.out,len(html))

if __name__=='__main__':main()
