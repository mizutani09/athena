#!/usr/bin/env python3
"""Create a self-contained Japanese results page with the main figures."""
import base64
import csv
from html import escape
from pathlib import Path

here=Path(__file__).resolve().parent
out=here/'results'
rows=list(csv.DictReader((out/'central_cube_20261213.csv').open()))

def figure(name,caption):
    image=base64.b64encode((out/name).read_bytes()).decode('ascii')
    return f'<figure><img src="data:image/png;base64,{image}"><figcaption>{escape(caption)}</figcaption></figure>'

selection=[r for r in rows if r['reference']=='uniform_N128']
body=''.join('<tr>'+''.join(f'<td>{escape(value)}</td>' for value in
    (r['problem'],r['root_N'],r['method'],f"{float(r['L1']):.6g}",
     f"{float(r['L1_inside']):.6g}",f"{float(r['L1_outside']):.6g}",
     r['newton_iterations'],r['fgmres_iterations']))+'</tr>' for r in selection)
page=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8">
<title>WOR-216 中央立方体SMRと法線二次の安全性</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1120px;margin:auto;padding:32px;color:#17212b}}
h1,h2{{line-height:1.3}} table{{border-collapse:collapse;font-size:14px;width:100%}}
th,td{{padding:5px 8px;border-bottom:1px solid #ccd3d9;text-align:right}} th:first-child,td:first-child{{text-align:left}}
figure{{margin:28px 0}}img{{max-width:100%;height:auto}}figcaption{{font-size:14px;color:#45515b}}
.lead{{background:#fff3db;padding:14px 18px;border-left:5px solid #c98200}}
code{{background:#f1f4f6;padding:1px 4px}} .small{{font-size:14px;color:#45515b}}</style></head><body>
<h1>WOR-216：中央立方体SMRと法線二次補間の安全性</h1>
<p class="lead"><strong>結論：</strong>法線二次のghost式 G = C<sub>t</sub>/2 + 3F<sub>0</sub>/4 − F<sub>1</sub>/4 は負の重みを持ち、正値性を無条件には保ちません。境界近くの正の細いパルスで法線二次だけを有効にすると負のghost輻射エネルギーで停止しました。現状のproduction既定値への採用は推奨しません。</p>
<h2>何を計算したか</h2><p>周期境界の[0,1]³、基底格子32³/64³、中央[0.25,0.75]³だけを1段細分化。すべて立方セル・8³ MeshBlockです。一様な密度・opacityの斜めcos波、三方向に変化する10倍の滑らかな物質係数を持つ斜めcos波、中央の正のGaussian pulseの3問題を比較しました。flux limiterは全問題で可変なので、一様物質の問題でも拡散係数Dは空間的に一定とは限りません。各12 step、固定dt=2.5×10⁻⁸、t=3×10⁻⁷。誤差は均一128³の数値解を各SMRセルへ保守的に平均して求めました。均一128³は解析的厳密解ではありません。物質係数はセル中心サンプルなので、その解像度差も誤差に含みます。</p>
<p>比較するSMR方式は現行、粗側接線補間だけ、粗側接線＋法線二次です。uniform64は基底セル幅がSMR N64と同じ対照で、最細セル幅が同じ対照ではありません。N64 SMRは491,520 active cells、uniform64は262,144、uniform128は2,097,152です。</p>
{figure('central_cube_accuracy_20261213.png','図1：最終Erの体積重み付きL1誤差。横軸はSMRの基底格子N。右図の狭いGaussianはN32で未解像のため、この2点から空間収束次数を読まない。')}
<p>10倍係数・基底N64では、現行1.23288×10⁻⁵、法線二次9.90947×10⁻⁶（19.6%低下）、同じ基底セル幅の均一N64は9.98705×10⁻⁶です。しかし法線二次のglobal L1の98.9%は未細分化の外側から来ます。中央を細かくするだけではglobal errorの改善が頭打ちです。一定係数では法線二次8.16324×10⁻⁶、現行1.22311×10⁻⁵。滑らかなcos波の2系列はN32→N64でおよそ二次の減少を示しますが、均一N128参照の有限解像度を含む2点推定です。</p>
{figure('central_cube_slice_20261213.png','図2：10倍係数問題のy,z≈0.5に沿った符号付きセル平均誤差。破線は粗細境界x=0.25,0.75。中心の改善と、未細分化外側に共通して残る誤差が見える。')}
<h2>正値性を壊す反例</h2><p>別計算で、正のGaussianを(0.32,0.5,0.5)に置き、幅0.02、背景Er=10⁻⁸としました。初期HDFから式を再構成したghost最小値は、粗側接線だけで−1.55604×10⁻⁶、粗側接線＋法線二次で−9.07902×10⁻³。実solverも初回stepでそれぞれ負のErを検知して停止しました。法線二次だけを有効にした場合も−8.93373×10⁻³で停止しました。したがって、負値の原因は接線補間のみに帰せません。現行方式は12 step完走し、active Erの最小値10⁻⁸、Er保存drift 1.51×10⁻¹⁵でした。失敗runは上の精度図から除外しています。</p>
<h2>数値的な健全性と限界</h2><p>滑らかな有効runは全12 step収束、最終active Er&gt;0、10倍係数N64のFGMRES真相対残差最大9.84×10⁻¹¹（目標10⁻¹⁰）。solverの共通face flux ledgerで、10倍係数N64の粗細対1,152組における積分flux相殺誤差は最大3.71×10⁻²²。Er全積分のdriftは最大8.0×10⁻¹⁵。急峻なパルスの停止はMPI/メモリの失敗ではなく、NR-FLDの明示的な負のEr検査によるものです。正値性を保つ変更をするなら、残差とJacobianへの同じ補間則の適用を含めて再検証が必要です。</p>
<h2>全数値（均一128³参照）</h2><table><thead><tr><th>問題</th><th>基底N</th><th>方式</th><th>global L1</th><th>中央平均L1</th><th>外側平均L1</th><th>Newton計</th><th>FGMRES計</th></tr></thead><tbody>{body}</tbody></table>
<p class="small">隔離branch: codex/wor216-central-cube-20261213。XD jobs 363795/363796/363802/363803/363804/363805。rawデータ: /home/kosuke/simulation/wor216_central_cube_20261213。main binary SHA-256 c63935e61c65c9add8be6751484056b348ffb6a41dcff5d43d604fa060076e0b、stress binary SHA-256 02327ded75f9b92b0cdfa681ccb088c1e21db24380fde9755aad2108a47b83fd。publication solver/default/TeXは変更していません。</p>
</body></html>'''
(out/'central_cube_report_ja_20261213.html').write_text(page)
