#!/usr/bin/env python3
"""Rebuild the self-contained Japanese report from the measured CSV and figures."""
import base64
import csv
import html
import statistics
from pathlib import Path

here=Path(__file__).resolve().parent
results=here/'results'
data=list(csv.DictReader((results/'guard_gaussian_periodic_scan_20261213.csv').open()))
timing=list(csv.DictReader((results/'guard_smooth_timing_20261213.csv').open()))
flux=list(csv.DictReader((results/'guard_flux_ledger_20261213.csv').open()))

def num(value): return float(value)
def image(name,caption):
    raw=(results/name).read_bytes()
    encoded=base64.b64encode(raw).decode('ascii')
    return f'<figure><img src="data:image/png;base64,{encoded}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'

def table(rows,heads):
    out=['<table><thead><tr>'+''.join(f'<th>{html.escape(h)}</th>' for h in heads)+'</tr></thead><tbody>']
    for row in rows:
        out.append('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in row)+'</tr>')
    return '\n'.join(out)+'</tbody></table>'

cases=sorted({r['case'] for r in data})
by={(r['case'],r['mode']):r for r in data}
case_rows=[]
for c in cases:
    a,b,h=(by[c,m] for m in ('current','guard','high'))
    er=num(a['L1'])
    ratio='— (信号が極小)' if er<1e-12 else f'{num(b["L1"])/er:.3f}'
    case_rows.append((c, ', '.join(f'{num(b[f"center_{d}"]):.3g}' for d in 'xyz'),
                      f'{er:.3e}',f'{num(b["L1"]):.3e}',ratio,
                      f'{100*int(b["initial_guard_fallback_faces"])/int(b["initial_interface_subfaces"]):.1f}%',
                      '成功' if h['returncode']=='0' else '負の Er で停止'))

med={m:statistics.median(num(r['rank0_cpu_seconds']) for r in timing if r['mode']==m)
     for m in ('current','high','guard')}
summary=[]
for width in ('02','04'):
    selected=[c for c in cases if c.endswith('_w'+width)]
    ratios=[num(by[c,'guard']['L1'])/num(by[c,'current']['L1']) for c in selected
            if num(by[c,'current']['L1'])>=1e-12]
    summary.append((width,len(selected),f'{min(ratios):.3f}',f'{statistics.median(ratios):.3f}',f'{max(ratios):.3f}'))
flux_guard=next(r for r in flux if r['mode']=='guard')

style='''body{font-family:system-ui,"Noto Sans CJK JP",sans-serif;max-width:1200px;margin:2em auto;padding:0 1.2em;line-height:1.65;color:#20242a}h1,h2{line-height:1.25}h2{border-bottom:1px solid #cad2da;padding-bottom:.2em;margin-top:2em}figure{margin:1.5em 0}figure img{max-width:100%;height:auto;border:1px solid #ddd}figcaption{font-size:.9em;color:#4d5863}table{border-collapse:collapse;font-size:.88em;width:100%;margin:1em 0}th,td{border-bottom:1px solid #d8dfe5;padding:.35em .5em;text-align:right}th:first-child,td:first-child{text-align:left}thead{background:#f3f6f8}code,pre{font-family:ui-monospace,SFMono-Regular,monospace;background:#f2f4f5}code{padding:.1em .2em}pre{padding:1em;overflow-x:auto}.note{background:#fff5da;border-left:4px solid #b78711;padding:.8em 1em}.good{background:#eaf6ed;border-left:4px solid #319557;padding:.8em 1em}'''
parts=['<!doctype html><html lang="ja"><meta charset="utf-8"><title>WOR-216: 正値ガードと Gaussian 配置試験</title>',
       f'<style>{style}</style><body>',
       '<h1>WOR-216：粗細界面補間の正値ガードと 3D Gaussian 配置試験</h1>',
       '<p>2026-12-13。これは独立した実験実装の検証記録です。publication solver、既定値、論文 TeX は変更していません。Feng et al. (2018) の Gaussian 配置試験に着想を得ていますが、同論文の Helmholtz 問題を再現した計算ではありません。</p>',
       '<div class="good"><strong>結果：</strong>中心・面・辺・角とその内外の16位置、幅2種の計32条件で、現行方式と選択ガードは全て12 step完走しました。無条件の法線二次補間は1/32のみ完走しました。幅0.04の界面近傍ではガードにより L1 誤差が最大42%減りました。幅0.02では精度差は小さく、負値回避が主な効果です。</div>',
       '<h2>1. 格子、物理、比較</h2>',
       '<p>周期箱 [0,1]³、中央 [0.25,0.75]³ を1段固定細分化。root 32³、finest 64³、8³ cells/MeshBlock、32 MPI ranks / 1 XD2000 P-debug node。uniform 64³ を同一初期状態・係数・時刻の数値対照とし、SMR セルへ体積平均して比較しました。幅0.02と0.04の正の周期 Gaussian（背景 Er=10⁻⁸、振幅1）を16位置に置きます。物質係数は中心立方体付近で滑らかに10倍変化し、variable flux limiter を有効化。gas motion、thermal exchange、radiation force は無効です。固定 dt=2.5×10⁻⁸ ×12、終了時刻 t=3×10⁻⁷、Newton/FGMRES tolerance=10⁻¹⁰。実際の nonlinear FLD 解を比較します。</p>',
       '<p>比較法は current（現行の正値保護つき補間）、high（粗側接線＋法線二次を全界面に適用）、guard（high を基本に危険な面のみ current へ戻す）の3種です。uniform64 は数値対照です。初期値と Er は cell average であり、対照の有限格子誤差と時間誤差を含みます。</p>',
       image('guard_gaussian_setup_20261213.png','中央の線が固定細分化領域の外形。点は Gaussian の中心位置。反対側や y/z 軸への回転対照も含む。'),
       '<h2>2. ガードの式と判定</h2>',
       '<p>高次法の fine ghost 値は G<sub>H</sub>=0.75F₀+0.5C<sub>t</sub>−0.25F₁。ここで F₀ は界面に最も近い fine cell、F₁ はその内側、C<sub>t</sub> は粗側の接線補間値です。F₁ に負の係数が付くため、すべて正の cell 値でも G<sub>H</sub> が負になり得ます。G<sub>H</sub>&lt;0.1 min(F₀,C<sub>t</sub>)、F₀≤0、C<sub>t</sub>≤0、または非有限値の場合だけ現行の二点補間へ戻します。非線形反復中に判定を変えると最初の pilot は停滞したため、判定面を1 timestep 内で固定しました。この10%は安全余裕の試験値であり、最適化された閾値ではありません。</p>',
       '<p>ガードの有無に応じて fine ghost、共通 face の D と DE moment、correction moment、および coarse-side の係数を同じ枝へ切り替える実験実装です。切替は MPI rank 内の面ごとの cache に保持します。複雑な AMR regrid・非線形結合系へ一般化した検証は未実施です。</p>',
       '<h2>3. 精度と安全性</h2>',
       table(summary,['Gaussian 幅','配置数','L1 比 最小','L1 比 中央','L1 比 最大']),
       '<p>比は guard/current。現行 L1&lt;10⁻¹²の中心配置は比の集計から除外しました。幅0.04では15配置の中央値が約0.665、幅0.02では約1.000です。無条件 high の31失敗は radiation energy の負値による停止です。失敗 run を精度集計には含めていません。</p>',
       image('guard_gaussian_scan_20261213.png','上段：guard/current の体積重み付き Er L1 誤差比。×は無条件 high の失敗、◇は基準誤差が極小で比を省略。下段：初期状態で現行補間へ戻す subface の割合。'),
       image('guard_gaussian_absolute_errors_20261213.png','各配置の絶対 L1 誤差。uniform N64 解へ SMR セル平均して比較。中心 pulse では界面まで信号がほぼ届かず誤差が極小。'),
       '<h3>全配置の数値</h3>',
       table(case_rows,['配置','Gaussian 中心 (x,y,z)','current L1','guard L1','guard/current','初期 fallback','high']),
       '<p>全32 guard run は非線形収束、12/12 step、retry 0、active Er の最小値は7.58×10⁻⁹以上、真の FGMRES 相対残差の最大は9.994×10⁻¹¹、総 Er 保存 drift の最大は3.51×10⁻¹⁴でした。current の最大 drift は1.31×10⁻¹³です。</p>',
       '<h2>4. 共通 flux、Jacobian、計算量</h2>',
       f'<p>幅0.02、face_in の1-step ledger では粗細面24組の積分 flux 相殺を直接照合し、guard の最大絶対差は {num(flux_guard["max_absolute_mismatch"]):.3e}、最大 flux に対する比は {num(flux_guard["mismatch_over_max_flux"]):.3e}。current と同じ丸め誤差水準でした。これはこの1条件の共通 flux を確認した結果です。</p>',
       '<p>同じ条件の global Jacobian-vector 診断では粗細境界 L2 相対差が current 5.339295687×10⁻⁷、guard 5.339295689×10⁻⁷でした。ガード固有の増大は観測されませんが、既存法にも残る不一致を解消した証拠ではありません。非線形結合や強い変係数を含む一般条件での Jv 整合は未確定です。</p>',
       f'<p>滑らかな10倍係数の12-step試験を同一 shared P-debug node で各3回測ると、rank 0 CPU time の中央値は current {med["current"]:.3f} s、high {med["high"]:.3f} s、guard {med["guard"]:.3f} s。guard/current={med["guard"]/med["current"]:.3f}。短い共有ノード計測なので、この差を本番性能の定量値として採用しません。FGMRES 総反復は current 60、high 48、guard 49。fallback face 判定に map 参照が入るため、より大きな専有ノード試験が必要です。</p>',
       '<h2>5. 再現資料と判断</h2>',
       '<p>XD jobs: 363810（初回 pilot：Newton 停滞）、363813（判定固定 pilot）、363814（非周期的な暫定 scan）、363815（周期化のため途中で取り消し）、363818（短い時間計測）、363819/363825（global Jv）、363821/363822（本 scan）、363831/363832（ledger）。本採用データは 363821/363822 の周期 Gaussian と 363831/363832 の ledger です。XD raw: <code>/work/mizutaniks/wor216_guard_periodic_20261213</code>、local raw: <code>/home/kosuke/simulation/wor216_guard_periodic_20261213</code>。各 run に input.used、hashes.txt、environment.txt、Slurm log、全 MPI rank log、HDF、hst、status を保存しています。source/binary SHA は raw root の source_hashes.txt に保存しています。</p>',
       '<p>CSV: <code>guard_gaussian_periodic_scan_20261213.csv</code>、<code>guard_flux_ledger_20261213.csv</code>、<code>guard_smooth_timing_20261213.csv</code>。図と HTML は同一 results ディレクトリ。入力 generator と解析・作図 script、Slurm script は本 branch の同じ検証ディレクトリにあります。</p>',
       '<div class="note"><strong>採用判断：</strong>選択的な低次 fallback は実装可能で、ここで試した鋭い Gaussian に対する正値性と粗細 flux の保存を確保しました。幅0.04の interface 近傍では精度も改善しました。ただし閾値、判定を固定する時点、既存 Jv 不一致、非線形結合・regrid・強い不連続係数・他の MeshBlock/MPI 配置を検証していません。production default への採用、既存論文 Figure の置換は保留します。</div>',
       '</body></html>']
output=results/'guard_gaussian_report_ja_20261213.html'
output.write_text('\n'.join(parts))
print(output)
