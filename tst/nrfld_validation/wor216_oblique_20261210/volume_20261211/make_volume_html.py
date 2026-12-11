#!/usr/bin/env python3
"""Self-contained HTML handoff for fully 3-D fixed-SMR diffusion."""
from __future__ import annotations
import argparse
import base64
import csv
from collections import Counter,defaultdict
from html import escape
import math
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
BASE=HERE.parent


def read(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def figure(path,caption):
    if not path.exists():return ''
    encoded=base64.b64encode(path.read_bytes()).decode('ascii')
    return (f'<figure><img src="data:image/png;base64,{encoded}" alt="{escape(caption)}">'
            f'<figcaption>{escape(caption)} · <a href="{path.stem}.pdf">PDF</a></figcaption></figure>')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--orbits',type=Path,required=True)
    p.add_argument('--representative-summary',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
    root=a.out.parent
    summary=read(a.summary)
    representative=read(a.representative_summary) if a.representative_summary else []
    quality=read(root/'quality_gate.csv') if (root/'quality_gate.csv').exists() else []
    errors=read(root/'role_errors.csv') if (root/'role_errors.csv').exists() else []
    comparisons=read(root/'on_off_comparisons.csv') if (root/'on_off_comparisons.csv').exists() else []
    orders=read(root/'convergence_orders.csv') if (root/'convergence_orders.csv').exists() else []
    regions=read(root/'regional_errors.csv') if (root/'regional_errors.csv').exists() else []
    orbits=read(a.orbits) if a.orbits.exists() else []
    counts=Counter(int(r['root_n']) for r in summary)
    gate=sum(r['all_pass']=='True' for r in quality)
    max_rotation=max((float(r['max_rotated_field_difference']) for r in orbits),default=float('nan'))
    max_energy=max(float(r['max_energy_relative_drift']) for r in summary)
    max_face=max(float(r['max_patch_mismatch_over_DAk'] or 0) for r in summary)
    min_er=min(float(r['min_Er']) for r in summary)
    smr_orders=[float(r['order']) for r in orders if r['kind']!='uniform']
    uniform_orders=[float(r['order']) for r in orders if r['kind']=='uniform']
    by_name={r['run_name']:r for r in summary}
    primary_band={}
    for kind in ('smr_on','smr_off'):
        fractions=[]
        for r in regions:
            if r['region']!='interface_band' or r['kind']!=kind or int(r['root_n'])!=64:continue
            case=by_name[r['run_name']]
            if float(case[f'length{case["slab_normal"]}'])==1.:
                fractions.append(float(r['fraction_of_global_L1']))
        primary_band[kind]=statistics.mean(fractions) if fractions else float('nan')
    box_rows=[]
    directions=sorted({(tuple(int(r[f'mode_n{i}']) for i in (1,2,3)),
                        tuple(float(r[f'length{i}']) for i in (1,2,3)))
                       for r in summary})
    for mode,lengths in directions:
        k=tuple(round(m/l,6) for m,l in zip(mode,lengths))
        box_rows.append(f'<tr><td>{escape(str(mode))}</td><td>{escape(str(lengths))}</td>'
                        f'<td>{escape(str(k))}</td></tr>')
    role_rows=[]
    by={(int(r['root_n']),r['slab_role'],r['kind']):r for r in errors}
    for n in sorted(counts):
        uniform=by.get((n,'uniform','uniform'))
        for slab_role in ('primary_normal','transverse_normal'):
            on=by.get((n,slab_role,'smr_on'))
            off=by.get((n,slab_role,'smr_off'))
            if not on or not off:continue
            u=float(uniform['L1_mean']) if uniform else float('nan')
            on_l1=float(on['L1_mean']);off_l1=float(off['L1_mean'])
            role_rows.append(f'<tr><td>{n}</td><td>{"主軸" if slab_role=="primary_normal" else "横方向軸"}</td>'
                             f'<td>{u:.3e}</td><td>{on_l1:.3e}</td><td>{off_l1:.3e}</td>'
                             f'<td>{off_l1/on_l1:.2f}</td><td>{on["orientation_count"]}/{off["orientation_count"]}</td></tr>')
    order_rows=''.join(f'<tr><td>{escape(r["slab_role"])}</td><td>{escape(r["kind"])}</td>'
                       f'<td>{r["root_n_1"]}→{r["root_n_2"]}</td>'
                       f'<td>{float(r["order"]):.3f}</td>'
                       f'<td>{r["orientations_1"]}/{r["orientations_2"]}</td></tr>' for r in orders)
    walls=defaultdict(list)
    for r in summary:walls[(int(r['root_n']),r['kind'])].append(float(r['wall_seconds']))
    wall_rows=''.join(f'<tr><td>{n}</td><td>{escape(kind)}</td><td>{len(values)}</td>'
                      f'<td>{statistics.median(values):.1f}</td>'
                      f'<td>{min(values):.1f}–{max(values):.1f}</td></tr>'
                      for (n,kind),values in sorted(walls.items()))
    fig_info=(
        ('volume_setup.png','3D初期分布のx–y断面とy–z断面。y–z面でも変化があるため、波数は一つの座標平面内に収まらない。'),
        ('volume_spatial_error.png','代表的な3D modeの最終Erと解析的BEセル平均との差。x–y断面とy–z断面を示し、誤差の正負は別々の対数カラースケールで表示。破線は比較用に全列へ表示したSMR界面位置で、uniform列には実際の界面はない。'),
        ('volume_orientation_matrix.png','12方向×3界面法線のSMR on誤差とoff/on比。対応する座標回転後の組は同じ値になる。'),
        ('volume_spatial_convergence.png','uniform、SMR on、SMR offの解析的BEセル平均に対するL1誤差。主軸法線と横方向法線を分けた。'),
        ('volume_vs_planar.png','以前の平面波と新しい3D波の誤差推移。物理的な|k|が異なるため、同じ絶対誤差を要求する比較ではない。'),
        ('rotation_overlap.png','同等な三次元波と界面を回転・反射して重ねた最終Er場の最大差。'))
    figures=''.join(figure(root/name,caption) for name,caption in fig_info)
    font=base64.b64encode((BASE/'results/NotoSansJP-subset.woff2').read_bytes()).decode('ascii')
    source_trees={r['source_tree'] for r in summary}
    binary_shas=sorted({r['binary_sha256'] for r in summary})
    rate=.06245676208333333*(2*math.pi)**2*(1+2*(4/7)**2)
    tau=1/rate
    decay=(1+rate*.00025)**-12
    representative_section=''
    if representative:
        if len(representative)!=1:raise ValueError('expected one N=128 representative')
        high=representative[0]
        def match(n):
            found=[r for r in summary if int(r['root_n'])==n
                   and all(r[f'mode_n{i}']==high[f'mode_n{i}'] and
                           r[f'length{i}']==high[f'length{i}'] for i in (1,2,3))
                   and r['kind']==high['kind'] and r['slab_normal']==high['slab_normal']]
            if len(found)!=1:raise ValueError(f'expected one N={n} match')
            return found[0]
        low32,low64=match(32),match(64)
        e32,e64,e128=(float(r['L1']) for r in (low32,low64,high))
        p32=math.log2(e32/e64);p64=math.log2(e64/e128)
        representative_section=(
            '<section><h2>N=128：代表1方向の完走結果</h2>'
            '<p>n=(1,1,1)、L=(1,1.75,1.75)、x法線SMR、接線再構成on。'
            'XD job 362246は32 MPI ranksで12 stepを完走し、t=0.003に到達した。'
            '全stepでNewton/FGMRESが収束し、正値性・全Er保存・粗細面flux相殺の個別判定を通過した。'
            'これは12方向×7条件のN=32/64行列とは別の単一方向の診断である。</p>'
            '<div class="scroll"><table><thead><tr><th>root N</th><th>finest N</th><th>MeshBlock辺長</th><th>L1誤差</th></tr></thead><tbody>'
            f'<tr><td>32</td><td>64</td><td>8</td><td>{e32:.6e}</td></tr>'
            f'<tr><td>64</td><td>128</td><td>8</td><td>{e64:.6e}</td></tr>'
            f'<tr><td>128</td><td>256</td><td>16</td><td>{e128:.6e}</td></tr>'
            '</tbody></table></div>'
            f'<p>観測二点次数は32→64で{p32:.3f}、64→128で{p64:.3f}。'
            '後者は2へ近づく傾向を示す。ただしN=128ではMeshBlock辺長が8から16へ変わり、'
            '他の11方向やuniform/off対照もないため、完全に同一構成の三点収束試験や全方向の2次精度の証明とは扱わない。</p>'
            f'<p>N=128: 最小Er={float(high["min_Er"]):.6f}、全Er最大相対変動={float(high["max_energy_relative_drift"]):.2e}、'
            f'粗細face不一致/(DA|k|)={float(high["max_patch_mismatch_over_DAk"]):.2e}、'
            f'最大真のFGMRES相対残差={float(high["max_fgmres_relative_residual"]):.2e}。'
            f'wall time={float(high["wall_seconds"]):.1f} s、Slurm MaxRSS=131,238,972 K。</p>'
            '<p>最初のpilot job 362010はSlurm記録上の割当CPUが1で時間切れになった。'
            '完走job 362246の割当CPUは32で、入力・binary SHAは同一。'
            '両jobの時間差を数値アルゴリズムや格子の効果として解釈しない。</p>'
            +figure(root/'volume_representative_n128.png',
                    '同じ物理modeのL1誤差。白抜きのN=128点はMeshBlock辺長16であり、他の2点は8。')
            +'<p>個別CSV: <a href="../n128_representative/summary.csv">summary.csv</a>、'
            '<a href="../n128_representative/regional_errors.csv">regional_errors.csv</a>、'
            '<a href="../n128_representative/quality_gate.csv">quality_gate.csv</a>。'
            'XDのrawとSlurm記録は技術報告に記載。</p></section>')
    html=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WOR-216 · 波数3成分の固定SMR拡散</title><style>
@font-face{{font-family:WORJP;src:url(data:font/woff2;base64,{font}) format("woff2")}}
*{{box-sizing:border-box}}body{{margin:0;background:#f5f8fc;color:#172338;font:16px/1.7 WORJP,system-ui,sans-serif}}
header{{background:#142943;color:white;padding:2.2rem max(1rem,calc((100vw - 1120px)/2))}}header h1{{line-height:1.2}}header p{{color:#dce8f4}}
main{{max-width:1120px;margin:auto;padding:1.5rem 1rem 4rem}}section{{background:white;border:1px solid #d7e0ea;border-radius:12px;padding:1.2rem 1.5rem;margin:0 0 1.2rem}}
h2{{margin:.1rem 0 .7rem;font-size:1.4rem}}p{{margin:.6rem 0}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:.7rem}}
.card{{padding:.8rem;border:1px solid #d7e0ea;border-radius:9px;background:#f9fbfe}}.card b{{display:block;font-size:1.25rem;color:#285a8e}}
.card span{{font-size:.86rem;color:#516079}}figure{{margin:1.1rem 0;padding:.6rem;border:1px solid #d7e0ea;border-radius:9px}}img{{display:block;width:100%;height:auto}}
figcaption{{font-size:.9rem;color:#516079;padding:.4rem}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:.5rem;border-bottom:1px solid #d7e0ea;text-align:left}}thead th{{background:#edf3f9}}.scroll{{overflow:auto}}
code{{background:#eef2f7;padding:.1rem .3rem;border-radius:4px;overflow-wrap:anywhere}}a{{color:#1c5f98}}
.note{{background:#fff7e9;border-left:4px solid #e0a43a;padding:.6rem .9rem}}
@media(max-width:680px){{.grid{{grid-template-columns:1fr}}section{{padding:1rem}}}}
</style></head><body><header><small>WOR-216 · 追加Verification · 2026-12-11</small>
<h1>波数が三方向に向く拡散と固定SMR界面</h1><p>x、y、zすべてに勾配を持つ周期Fourier modeで、接線再構成の精度、保存性、回転対称性を調べる。</p></header><main>
<section><h2>計算の範囲</h2><div class="grid"><div class="card"><b>12方向</b><span>主軸3×横2軸の符号4</span></div>
<div class="card"><b>N=32: {counts[32]}/84 · N=64: {counts[64]}/84 · N=128代表: {len(representative)}</b><span>各方向uniform 1＋SMR 6。N=128は別枠の代表1方向。</span></div>
<div class="card"><b>{max_rotation:.2e}</b><span>回転・反射後の最大Er場差（解析済みorbit）</span></div></div>
<p>全12方向は、主軸をx/y/zから選び、残り二つの軸の整数波数に±1の符号をそれぞれ選ぶ。cosineではkと−kは同じ模様なので、主軸成分を+1に固定する。1方向につきuniform 1、SMR法線x/y/z×接線再構成on/offで6、計7条件。したがってfull matrixは12×7=84条件/解像度。</p></section>
<section><h2>物理設定と参照解</h2><p>代表例は <code>Er=1+0.05 cos[2π(x+y/1.75+z/1.75)]</code> の厳密なセル平均。周期領域L=(1,1.75,1.75)、立方セル・立方MeshBlock、中央半分の固定SMR slab。波数はk/2π=(1,4/7,4/7)、主軸との角は38.942441°。波数を座標の置換・反射で全方向へ回す。</p>
<p>D=0.06245676208333333、一定opacity 4、固定limiter λ=1/3、radiation-only、gas motion・thermal exchange・radiation force・mixed-frame terms無効。固定Δt=0.00025を12 step、t=0.003。solverはnative Newton–FGMRES+MG、非線形・線形許容値1e−10、接線fallback無効。</p>
<p>振幅の拡散時間はτ=1/(D|k|²)={tau:.6f}コード単位で、終了時刻はその{.003/tau*100:.3f}%。参照BE振幅は初期の{decay:.6f}倍。各stepの実測Δtで <code>A_(j+1)=A_j/(1+D|k|²Δt_j)</code> を適用し、各方向のsinc因子を掛けて厳密なcell averageを求める。数値解もleaf cell平均として比較する。</p>
<details><summary>12方向の整数modeと周期箱</summary><div class="scroll"><table><thead><tr><th>n</th><th>L</th><th>k/2π</th></tr></thead><tbody>{''.join(box_rows)}</tbody></table></div></details></section>
<section><h2>主要な図</h2>{figures}</section>
<section><h2>数値結果</h2><p>global volume-weighted absolute L1。off/onが大きいほど接線再構成が誤差を下げた。uniformは法線の概念がないため一方向につき1条件。</p>
<div class="scroll"><table><thead><tr><th>root N</th><th>SMR界面法線の役割</th><th>uniform</th><th>SMR on</th><th>SMR off</th><th>off/on</th><th>on/off方向数</th></tr></thead><tbody>{''.join(role_rows)}</tbody></table></div>
<h3>観測収束次数</h3><div class="scroll"><table><thead><tr><th>法線の役割</th><th>格子</th><th>root N</th><th>次数p</th><th>方向数</th></tr></thead><tbody>{order_rows}</tbody></table></div></section>
<section><h2>誤差の読み方</h2><p>N=32→64の二点で測った次数はuniformで{uniform_orders[0]:.3f}、SMRで{min(smr_orders):.3f}～{max(smr_orders):.3f}。uniformはほぼ2次だが、今回のSMRの二点だけから漸近的2次精度を主張しない。</p>
<p>N=64の主軸法線では、各界面から2/N以内のbandは領域体積の12.5%で、全絶対L1誤差の{100*primary_band['smr_on']:.1f}%（再構成on）、{100*primary_band['smr_off']:.1f}%（off）を含む。界面での誤差集中が全体誤差に影響する。一方、横方向法線の改善は広い領域へ分布する。</p></section>
{representative_section}
<section><h2>数値的健全性・限界</h2><p>N=32/64の行列で判定合格{gate}/{len(quality)}。最小Er={min_er:.6f}、最大相対総Er変動={max_energy:.2e}、共有粗細face flux不一致をDA|k|で割った最大値={max_face:.2e}。回転後の場差は最大{max_rotation:.2e}。すべて保存されたsolver logとHDFで評価した。</p>
<p>N=64の16-rank uniform試行12件はMPI tag上限で開始時に失敗した。同じ物理入力、binary、MeshBlockで32 ranksへ変更して再実行し、成功した各方向の解だけを数値比較に採用した。失敗記録はXD rawに保持した。</p>
<p class="note">以前の平面波は主軸から29.745°で、今回の三次元波は38.942°。|k|と拡散時間が異なるため、誤差の絶対値が一致する必要はない。各々の参照解との収束と、同等な三次元配置を回した時の一致を評価する。一定係数・固定SMRの結論を変動opacityや動的AMRへ一般化しない。</p></section>
<section><h2>再現資料</h2><p>verification source tree: <code>{escape(', '.join(source_trees))}</code>。実行binary SHA: <code>{escape(', '.join(binary_shas))}</code>。入力、source commit、binary SHA、wall time、環境フラグは各runの<code>command.json</code>と<code>input.used</code>。XD raw: <code>/work/mizutaniks/wor216_volume_20261211/runs/</code>、local raw: <code>/home/kosuke/simulation/wor216_volume_runs_20261211/</code>。</p>
<p>数値表: <a href="summary.csv">summary.csv</a>、<a href="regional_errors.csv">regional_errors.csv</a>、<a href="role_errors.csv">role_errors.csv</a>、<a href="on_off_comparisons.csv">on_off_comparisons.csv</a>、<a href="convergence_orders.csv">convergence_orders.csv</a>、<a href="quality_gate.csv">quality_gate.csv</a>、<a href="orbit_summary.csv">orbit_summary.csv</a>、<a href="rotation_pairs.csv">rotation_pairs.csv</a>、<a href="excluded_attempts.csv">excluded_attempts.csv</a>。</p></section>
</main></body></html>'''
    a.out.write_text(html)
    print(a.out,'bytes',len(html))


if __name__=='__main__':main()
