#!/usr/bin/env python3
"""Build a standalone Japanese HTML summary from saved CSV/figures."""
import base64
import csv
import html
from pathlib import Path

here = Path(__file__).resolve().parent
results = here / 'results'


def read(name):
    with (results / name).open() as stream:
        return {row['case']: row for row in csv.DictReader(stream)}


follow = read('athena_highR_followup_20261212.csv')
cubic = read('athena_highR_cubic_20261212.csv')
var = read('athena_cubic_varcoeff_20261212.csv')
box = read('athena_highR_box_pilot_20261212.csv')
box_main_path = results / 'athena_highR_box_main_20261212.csv'
box_main = read(box_main_path.name) if box_main_path.exists() else None
combined_path = results / 'athena_highR_varcoeff10_20261212.csv'
combined = read(combined_path.name) if combined_path.exists() else None
no_post_path = results / 'highR_no_post_smooth_full_20261212.csv'
no_post = list(csv.DictReader(no_post_path.open())) if no_post_path.exists() else []


def img(name, alt):
    payload = base64.b64encode((results / name).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{payload}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>'


def tr(label, row):
    return '<tr><th>' + html.escape(label) + '</th><td>' + f"{float(row['L1_vs_N128']):.6e}" + '</td><td>' + \
        f"{100*float(row['interface_band_fraction_of_global_L1_vs_N128']):.1f}%" + '</td><td>' + \
        str(row.get('fgmres_total_iterations', '—')) + '</td><td>' + \
        str(row.get('newton_total_iterations', '—')) + '</td></tr>'


table = ''.join([
    tr('現行', cubic['current']),
    tr('Fine 4 sibling の接線補間のみ', follow['fine_bilinear']),
    tr('法線二次のみ', follow['normal_only']),
    tr('法線二次＋粗側接線', cubic['cellavg_pi']),
    tr('法線三次 2C+2F＋粗側接線', cubic['cubic']),
])
combined_html = '<p>高 R と opacity 10 倍変化を同時に入れた比較結果は下記CSV参照。</p>'
if combined:
    rows = ''.join(f'<tr><th>{html.escape(k)}</th><td>{float(v["L1_vs_N128"]):.6e}</td><td>{v["fgmres_total_iterations"]}</td></tr>' for k,v in combined.items())
    combined_html = '<p>高 R＋opacity 10 倍変化。uniform N128 の有限解像度参照に対する結果。</p><table><tr><th>方式</th><th>Er L1</th><th>FGMRES 総反復</th></tr>' + rows + '</table>'
no_post_html = ''
if no_post:
    rows = ''.join('<tr><th>{}</th><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{:.3e}</td></tr>'.format(
        html.escape(r['problem']), html.escape(r['method']), r['post_schur_smooth'],
        r['newton_iterations'], r['fgmres_iterations'], float(r['L1_vs_N128'])) for r in no_post)
    no_post_html = '<h2>FGMRES 総反復が増えた理由：12 step の対照診断</h2><p>現行の多段格子では線形解の後に補正を16回平滑化する。高次界面補間ではこの平滑化後、最初のNewton補正の非線形残差が十分に下がらず、追加Newton反復が必要になる。同一バイナリ・物理条件でこの平滑化のみ0回にすると、二次・三次のNewton総数は一定opacityで36→12、10倍変動opacityで24→12へ下がった。FGMRES一回当たりの反復は元々増えておらず、総回数増加は追加Newton solveによるもの。最終Er場の最大差は全条件で6.6e−12以下で、誤差順位は実質的に不変。これは実験的高次方式での診断であり、production default変更の提案ではない。</p><table><tr><th>問題</th><th>方式</th><th>後平滑化回数</th><th>Newton総数</th><th>FGMRES総数</th><th>Er L1</th></tr>' + rows + '</table>'

html_text = f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>WOR-216 界面補間の追試</title>
<style>body{{font-family:Arial,"Noto Sans JP",sans-serif;max-width:1050px;margin:2rem auto;padding:0 1.2rem;color:#20252b;line-height:1.55}}h1,h2{{color:#183751}}h2{{border-bottom:1px solid #aebcc9;padding-bottom:.2rem;margin-top:2.1rem}}table{{border-collapse:collapse;width:100%;font-size:.9rem}}th,td{{border-bottom:1px solid #d6dce0;text-align:left;padding:.4rem .55rem}}tr:nth-child(even){{background:#f5f7f9}}figure{{margin:1.5rem 0}}img{{max-width:100%;height:auto}}figcaption{{font-size:.88rem;color:#4b5563}}.callout{{background:#eaf2fa;border-left:4px solid #28699b;padding:.7rem 1rem}}.caution{{background:#fff3df;border-left:4px solid #b86a00;padding:.7rem 1rem}}code{{background:#eff1f3;padding:.05rem .2rem}}</style></head><body>
<h1>WOR-216：Feng et al. と関連文献に基づく界面補間の追加検証</h1>
<p>2026-12-12 ／隔離 branch <code>codex/wor216-interface-literature-diagnostics-20261212</code>。既存 publication solver・既定値・論文 TeX は変更していない。</p>
<div class="callout"><strong>要点：</strong>この高 R の斜め波では、接線方向だけの補間変更は効かず、粗細境界の<strong>法線勾配</strong>が主要な誤差源。法線を二次化し粗側接線を使うと、現行比で L1 は約 3.6 分の 1。さらに二粗二細の三次補間で約 4.0 分の 1になる。ただし 100 倍 opacity 変化では改善は 0.44% であり、万能な改善ではない。</div>
<h2>何を比較したか</h2><p>周期箱 (1,1.75,1.75) の <code>Er=1+0.5 cos[2π(x+y/1.75+z/1.75)]</code> を放射のみで拡散。中央 x slab を固定 SMR とし、root N32・finest N64、12×2.5e−8 で t=3e−7 まで計算した。Flux limiter は可変、opacity はまず一定。各方式は同じ binary・入力・MPI 配置で比較し、uniform N128 のセル平均へ保守的に集約した有限解像度数値解を参照にした。</p>
<table><tr><th>方式</th><th>global Er L1</th><th>界面帯の誤差寄与</th><th>FGMRES 総反復</th><th>Newton 総反復</th></tr>{table}</table>
<p>比較対照の uniform N32（SMR 粗セル幅）は L1=8.28686e−6、uniform N64（最細セル幅）は 1.75059e−6。三次方式の 7.56956e−6 は粗幅 uniform をわずかに下回るが、最細幅 uniform には及ばない。参照解は厳密解ではなく、これらは一つの平滑な試験での順位。</p>
{img('figure_highR_interface_ablation_20261212.png','左：高 R 試験の体積重み付き Er L1。右：x に沿った平均絶対誤差。破線は x=0.25,0.75 の粗細界面。')}
{no_post_html}
<h2>局所 flux を別に診断</h2><p>解析的な初期セル平均を候補ステンシルに代入し、連続 LP-FLD flux を面積積分した値と比較した。QIF Π/Λ、粗セルだけの Zhang 型二次多項式、二粗二細三次 ghost、直接三次 face 勾配を含む。後二つのうち Athena++ に統合したのは三次 ghost のみ。直接 face 勾配と Zhang 型は局所 oracle であり、solver の結果ではない。</p>
{img('figure_highR_face_oracle_20261212.png','局所解析 oracle の平均絶対 face-flux 誤差。正確なセル平均を与えたときの stencil 自体の誤差で、実際の lagged 拡散係数は含まない。')}
<h2>変動する係数と非線形 FLD</h2><p>滑らかな opacity 10 倍変化では、現行→三次の Er L1 は {float(var['contrast10_current']['L1_vs_N128']):.3e} → {float(var['contrast10_cubic']['L1_vs_N128']):.3e}（3.82% 低下）。100 倍では {float(var['contrast100_current']['L1_vs_N128']):.3e} → {float(var['contrast100_cubic']['L1_vs_N128']):.3e}（0.44% 低下）。これらは λ=1/3 固定であり、完全な非線形 FLD ではない。100 倍では粗いままの領域が global 誤差を支配する。</p>{combined_html}
<h2>corner/edge の安全性</h2><p>box 状の固定 refinement（322 MeshBlocks）の 12 step 計算でも、現行・三次とも正の Er、総 Er drift &lt;1.6e−15、Newton/FGMRES 収束を確認。既存 uniform N128 数値参照に対する global L1 は現行 1.44158e−5 → 三次 8.47463e−6（41.2% 低下）。ただし同じ粗幅の uniform N32 は 8.28686e−6 で、三次 box はこれを約 2.3% 上回る。実 solver の積分 face ledger で x/y/z 全方向の coarse/fine 504 対×12 cycle を照合し、最大相対不一致は三次 4.90e−14。これは揃った box patch の面積積分保存性を示すが、任意の regrid や各 subface 単位の保証ではない。</p>
<h2>文献から得た候補</h2><ul><li><a href="https://doi.org/10.1016/j.jcp.2017.09.065">Feng et al. (2018)</a>：LIF/QIF と flux balancing。FAS force correction は現行共通 face flux と重ねない。</li><li><a href="https://doi.org/10.1137/040609069">Pernice &amp; Philip (2006)</a>：放射拡散 AMR の粗側接線整列後、fine face flux を直接計算するか法線ghostを補間し、coarse flux は fine flux の和とする。直接 face flux は次の独立候補。</li><li><a href="https://arxiv.org/abs/1302.6303">Philip et al. (2013)</a>：3D非平衡放射拡散では高次補間の負値リスクを指摘し、線形補間で二次収束を得る。複雑なedge/cornerを別に扱う。</li><li><a href="https://doi.org/10.1016/j.cma.2011.07.009">Zhang (2011)</a>：粗セル平均から保存的多次元多項式を作る方法。局所 oracle で候補を試した。</li><li><a href="https://doi.org/10.1016/j.jcp.2013.12.020">Pletzer et al. (2014)</a>：二次 ghost、調整体積。後者は BE の質量項も変えるため今回の単一スイッチ比較には含めない。</li><li><a href="https://doi.org/10.1016/j.cma.2009.01.023">Chang &amp; Yuan (2009)</a>：変係数に合わせた保守的 face stencil の設計参考。</li><li><a href="https://doi.org/10.3847/1538-4365/acc2c0">Tomida &amp; Stone (2023)</a>：Athena++ 自己重力 MG の関連例。ただし NR-FLD の物理 face operator と区別する。</li></ul>
<p>OpenAlex で Feng を引用する 33 件を title screening した。網羅的全文精査ではない。候補の選定と DOI は CSV・技術報告に記録した。</p>
<div class="caution"><strong>採用判断：</strong>法線勾配は有力な改良対象。ただし、完全な変係数・可変limiter問題のglobal L1改善は最良でも約13%で劇的ではない。coarse領域の誤差、実際のlagged face coefficient、強い不連続、物質結合、regrid、正値性を診断する。production 採用は保留。</div>
<h2>再現先</h2><p>source commit <code>4f45ccfd834e88465ab25fb0c562023504a4f56e</code>、src tree <code>4b44050a8fb2ff951770d36901b95a92c82e7b55</code>、XD binary SHA-256 <code>1f11ea19ff3fb8d913c64d981a184dd8b241ed9f7e9236ac0995c5ff6ce761c0</code>。CSV・input・batch script・再作図 Python は本 HTML と同じディレクトリの親にある。raw HDF/log は <code>/home/kosuke/simulation/wor216_highR_*</code>。追加の平滑化診断 raw は <code>/home/kosuke/simulation/wor216_highR_no_post_full_20261212</code>。Slurm 362853, 362861/862/865, 362867, 362870/874, 362871/880, 362878/879, 362985/986/988 は全て完了。</p>
</body></html>'''
out = results / 'followup_report_ja_20261212.html'
out.write_text(html_text)
print(out, len(html_text), 'bytes')
