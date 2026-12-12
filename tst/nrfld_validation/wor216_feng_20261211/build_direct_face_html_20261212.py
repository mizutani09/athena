#!/usr/bin/env python3
"""Build a standalone Japanese report for the direct-face trial."""
import base64
import csv
from collections import defaultdict
from html import escape
from pathlib import Path

here = Path(__file__).resolve().parent
results = here / 'results'


def read(name):
    with (results / name).open() as f:
        return list(csv.DictReader(f))


main = read('direct_face_main_20261212.csv')
cost = read('direct_face_costs_20261212.csv')
box = read('direct_face_box_20261212.csv')[0]
methods = ('current','cellavg_pi','cubic','direct')
labels = {'current':'現行','cellavg_pi':'cell-average Π',
          'cubic':'三次 ghost','direct':'直接 face 勾配'}


def image(name, caption):
    payload=base64.b64encode((results/name).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{payload}"><figcaption>{escape(caption)}</figcaption></figure>'


def table_accuracy(problem):
    rows=[]
    for method in methods:
        r=next(x for x in main if x['problem']==problem and x['method']==method
               and x['post_schur_smooth']=='0')
        rows.append(f'<tr><th>{labels[method]}</th><td>{float(r["L1_vs_N128"]):.7e}</td>'
                    f'<td>{int(r["newton_iterations"])}</td><td>{int(r["fgmres_iterations"])}</td>'
                    f'<td>{float(r["min_Er"]):.6f}</td></tr>')
    return '<table><tr><th>方式</th><th>global Er L1</th><th>Newton</th><th>FGMRES</th><th>最小 Er</th></tr>'+''.join(rows)+'</table>'


def table_post():
    rows=[]
    for problem in ('constant','varcoeff10'):
        for r in sorted((x for x in cost if x['group']=='post_sweep' and x['problem']==problem),
                        key=lambda x:int(x['post_schur_smooth'])):
            rows.append(f'<tr><td>{"一定" if problem=="constant" else "opacity 10倍"}</td>'
                        f'<td>{r["post_schur_smooth"]}</td><td>{r["newton_iterations"]}</td>'
                        f'<td>{r["fgmres_iterations"]}</td><td>{r["wall_seconds_with_startup"]}</td></tr>')
    return '<table><tr><th>opacity</th><th>後平滑化</th><th>Newton</th><th>FGMRES</th><th>経過秒*</th></tr>'+''.join(rows)+'</table>'


def table_timing():
    samples=defaultdict(list)
    for r in cost:
        if r['group']=='timing':
            samples[(r['problem'],r['method'])].append(float(r['wall_seconds_with_startup']))
    rows=[]
    for problem in ('constant','varcoeff10'):
        for method in methods:
            t=sorted(samples[(problem,method)])
            rows.append(f'<tr><td>{"一定" if problem=="constant" else "opacity 10倍"}</td>'
                        f'<th>{labels[method]}</th><td>{t[1]:.2f}</td><td>{t[0]:.2f}–{t[2]:.2f}</td></tr>')
    return '<table><tr><th>opacity</th><th>方式</th><th>中央値 秒*</th><th>実測範囲 秒*</th></tr>'+''.join(rows)+'</table>'


body=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>WOR-216 直接face勾配の試験</title>
<style>body{{max-width:1100px;margin:2em auto;padding:0 1.2em;font:16px/1.6 Arial,"Noto Sans JP",sans-serif;color:#202832}}h1,h2{{color:#183751}}h2{{margin-top:2em;border-bottom:1px solid #adb8c4}}table{{border-collapse:collapse;width:100%;font-size:.9em}}th,td{{border-bottom:1px solid #d8dfe5;padding:.4em;text-align:left}}tr:nth-child(even){{background:#f5f7fa}}figure{{margin:1.6em 0}}img{{max-width:100%;height:auto}}figcaption{{font-size:.85em;color:#475569}}.callout{{background:#eaf3fb;padding:1em;border-left:4px solid #276b9b}}.caution{{background:#fff4df;padding:1em;border-left:4px solid #b96b10}}code{{background:#edf0f3;padding:0 .2em}}</style></head><body>
<h1>WOR-216：直接fine-face勾配の実装試験と計算量</h1>
<p>2026-12-12。隔離branch <code>codex/wor216-direct-face-20261212</code>。publication solver、既定値、論文TeXは未変更。</p>
<div class="callout"><b>結論：</b>局所oracleで有望だった直接face勾配は、12 stepの実計算では三次ghost方式を上回らなかった。一定opacityではglobal Er L1が約0.4%、可変opacityでは約0.5%大きい。反復回数も同じ。計算量に効いたのは、実験的高次界面方式に対する後平滑化の除去である。</div>
<h2>何を実装したか</h2><p>二つの粗セル平均 C0,C1 と二つのfineセル平均 F0,F1 から、fine幅 h に対する界面法線勾配を <code>h grad_n E = -23/30 C0 + 1/15 C1 + 37/60 F0 + 1/12 F1</code> とする。粗側セルは接線方向に既存の粗側補間で整列した。この式は定数～三次多項式で厳密。Athena++の既存残差・Jacobian作用に同じface式を渡すため、等価なfine ghost値に変換した。粗側fluxはfine subface fluxの面積平均を共有する。<code>ATHENA_WOR216_DIRECT_FACE=1</code> のときだけ有効。</p>
<p>独立した有理数単体試験で多項式再現と粗細face fluxの代数的一致を確認。1 step pilotの凍結係数Jv有限差分との差は界面で約9.4e−13、solver記録の共通fluxは98 face対で最大相対不一致1.79e−14。refreshed closureとの差はproduction Newton Jvの誤差ではない。</p>
<h2>12 step比較</h2><p>可変LP flux limiter、3D斜めradiation mode、固定x-slab SMR、root N32/finest N64、32 MPI ranks、dt=2.5e−8×12。Newton/FGMRES閾値はどちらも1e−10。post-Schur平滑化は全方式0回で揃えた。Er L1は保存的に平均したuniform N128有限解像度解への比較で、厳密解ではない。</p>
<h3>一定opacity</h3>{table_accuracy('constant')}
<h3>滑らかに10倍変化するopacity</h3>{table_accuracy('varcoeff10')}
{image('figure_direct_face_accuracy_20261212.png','global Er L1。破線は同じ粗セル幅のuniform N32。直接face方式は三次ghostとほぼ同じで、より低い誤差にはならない。')}
<p>全10 runで12/12 step収束、正のEr、retryなし。真の線形相対残差は各runのCSVに保存。box型の固定細分化でも直接face方式はL1={float(box['L1_vs_N128']):.7e}、三次ghostの既存結果8.4746305e−6とほぼ同じ。Newton/FGMRES総数は{box['newton_iterations']}/{box['fgmres_iterations']}。12 step、x/y/z全方向の共通block-face flux 504対の最大相対不一致は{float(box['max_common_face_relative_mismatch']):.2e}。</p>
<h2>FGMRES回数と後平滑化</h2><p>直接face方式を同じbinary・入力で後平滑化0、1、2、4、8、16回に変えた。たった1回でも追加Newton solveが生じ、FGMRES総反復も増えた。収束条件を緩めた結果ではない。</p>
{table_post()}
{image('figure_direct_face_post_smooth_20261212.png','12 step合計のNewton solve数とFGMRES反復数。0回だけ追加Newton solveが不要。')}
<p>MG前処理の前後平滑化を既定2/2から1/1へ減らすと収束するが、FGMRESは一定opacityで48→72、10倍opacityで36→48に増えた。0/0では両問題とも最初の線形solveが200反復上限で未収束。0/0の失敗runは精度・時間比較に含めない。</p>
<h2>時間測定の限界</h2><p>post=0、MG=2/2で各方式を3回測定し、順序を反転した。共有M-testノードでの診断計算で、時間にはMPI起動とHDF出力を含む。この数秒差をproduction性能優位とは主張しない。</p>{table_timing()}
{image('figure_direct_face_timing_20261212.png','各方式3回の経過時間の中央値と実測範囲。共有testノード・MPI起動・出力込み。')}
<p>*経過秒はこの小規模試験のwall time。FGMRESの反復数と同一の計算コストではない。peak RSSを/usr/bin/timeで示すとmpirun launcherのみになり得るため、rankごとのメモリ値として報告しない。</p>
<h2>判断と次の候補</h2><div class="caution"><b>直接face方式の採用は見送り。</b>局所初期flux oracleでは三次ghostより良かったが、実際の非線形係数を用いた時間発展では大域誤差とコストに利点が確認できない。高次界面補間を採用するなら、後平滑化との作用素整合性を先に設計・検証すべき。現時点でproduction既定値の変更はしない。</div>
<p>次の独立研究候補は、強いopacity変化に合わせた保守的な係数重み付きface transmissibilityと、粗いままの領域の誤差を減らすrefinement配置である。前者は<a href="https://doi.org/10.1137/040609069">Pernice &amp; Philip (2006)</a>の放射拡散AMRで論じられる界面fluxの考え方、<a href="https://doi.org/10.1016/j.cma.2009.01.023">Chang &amp; Yuan (2009)</a>の変係数非整合格子の設計が参考になる。物理残差、Jv、MG前処理を揃えた新しいoperatorとして検証する必要がある。</p>
<h2>再現性</h2><p>実験source commit <code>f97ca7d94db69fee47ae5aec67e5a7f080590540</code>、src tree <code>bbd3938f223fecc9cb753dbf1e96811da6bb7589</code>。XD binary SHA-256 <code>71df15ccd5c2c5a0e3bac78ee8968fdd14a01e5450f8411383bc3433a38dfb22</code>、mpicxx -O3 -std=c++11、NGHOST=2。Slurm 363003、363005、363013、363014、363015、363016。入力、job script、環境記録、CSV、再生成Pythonは本HTMLの親フォルダ。raw HDF/logは <code>/home/kosuke/simulation/wor216_direct_face_*</code>、<code>/home/kosuke/simulation/wor216_direct_post_sweep_20261212</code>、<code>/home/kosuke/simulation/wor216_direct_timing_20261212</code>、<code>/home/kosuke/simulation/wor216_direct_mg_sweep_20261212</code>、<code>/home/kosuke/simulation/wor216_direct_box_20261212</code>。</p>
</body></html>'''
path = results / 'direct_face_report_ja_20261212.html'
path.write_text(body)
print(path, len(body))
