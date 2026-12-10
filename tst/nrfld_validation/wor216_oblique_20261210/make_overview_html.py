#!/usr/bin/env python3
"""Build a single-file Japanese overview from the archived WOR-216 results.

Usage: python3 make_overview_html.py
The PNG figures are embedded as data URLs; the output can be opened offline.
"""
from __future__ import annotations

import base64
import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUTPUT = RESULTS / "wor216_oblique_overview.html"
GITHUB = (
    "https://github.com/mizutani09/athena/tree/"
    "codex/wor216-oblique-diffusion-20261210/"
    "tst/nrfld_validation/wor216_oblique_20261210"
)


def read_csv(name):
    with (RESULTS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def best(summary, case, n, kind):
    matches = [row for row in summary if row["case"] == case
               and int(row["root_nx"]) == n and row["kind"] == kind]
    if case == "D":
        with_16 = [row for row in matches if row["meshblock_size"] == "16"]
        if with_16:
            matches = with_16
    if len(matches) != 1:
        raise ValueError((case, n, kind, len(matches)))
    return matches[0]


def image(name, alt):
    data = base64.b64encode((RESULTS / name).read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{escape(alt)}" loading="lazy">'


def figure(name, caption, alt=None):
    pdf = name.replace(".png", ".pdf")
    return (
        '<figure class="plot">' + image(name, alt or caption)
        + f'<figcaption>{caption} <a href="{escape(pdf)}">PDFを開く</a></figcaption>'
        + '</figure>'
    )


def sci(value):
    return f"{float(value):.3e}"


def main():
    summary = read_csv("summary.csv")
    orders = read_csv("orders.csv")
    labels = {"A": "法線 x", "B": "接線 y", "C": "斜め x+y", "D": "三次元 x+y+z"}
    matrix_rows = []
    order_rows = []
    for case in "ABCD":
        uniform, on, off = (best(summary, case, 128, kind)
                            for kind in ("uniform", "smr_on", "smr_off"))
        matrix_rows.append(
            "<tr><th scope='row'>" + case + " <span class='muted'>"
            + labels[case] + "</span></th>"
            + "".join(f"<td class='num'>{sci(row['L1'])}</td>"
                      for row in (uniform, on, off))
            + f"<td class='num'><strong>{float(off['L1'])/float(on['L1']):.1f}×</strong></td></tr>"
        )
        by_kind = {}
        for kind in ("uniform", "smr_on", "smr_off"):
            relevant = [row for row in orders if row["case"] == case
                        and row["kind"] == kind and row["root_nx_1"] == "64"
                        and row["root_nx_2"] == "128"]
            if len(relevant) != 1:
                raise ValueError((case, kind, "order"))
            by_kind[kind] = float(relevant[0]["observed_L1_order"])
        order_rows.append(
            f"<tr><th scope='row'>{case}</th>"
            + "".join(f"<td class='num'>{by_kind[kind]:.3f}</td>"
                      for kind in ("uniform", "smr_on", "smr_off"))
            + "</tr>"
        )
    flux_rows = []
    for n in (32, 64, 128):
        on = best(summary, "B", n, "smr_on")
        off = best(summary, "B", n, "smr_off")
        flux_rows.append(
            f"<tr><th scope='row'>{2*n}</th>"
            f"<td class='num'>{sci(on['subface_abs_mean_over_DAk'])}</td>"
            f"<td class='num'>{sci(off['subface_abs_mean_over_DAk'])}</td></tr>"
        )
    max_energy = max(float(row["max_energy_relative_drift"]) for row in summary)
    max_face = max(float(row["max_patch_mismatch_over_DAk"]) for row in summary
                   if row["max_patch_mismatch_over_DAk"])
    font = base64.b64encode((RESULTS / "NotoSansJP-subset.woff2").read_bytes()).decode("ascii")
    license_text = escape((RESULTS / "NotoSansJP_OFL.txt").read_text())
    assert len(summary) == 39
    assert all(row["newton_log_complete"] == "True"
               and row["fgmres_log_complete"] == "True" for row in summary)

    panels = []
    for case, title in (("B", "接線のみ：Case B"), ("C", "x–y斜め：Case C"),
                        ("D", "三次元斜め：Case D")):
        panels.append(
            f'<details class="case-panel" {"open" if case == "C" else ""}>'
            f'<summary><strong>{title}</strong><span>最終場と誤差を見る</span></summary>'
            + figure(f"figure_b_case{case}_final_error.png",
                     "上から uniform、SMR再構成あり、なし。右列は analytic BE cell average からの符号付き誤差。各行で同じ色範囲。")
            + figure(f"figure_b_case{case}_interface_zoom.png",
                     "左側の粗細境界 x=0.25 を拡大。同じ狭い色範囲を使い、再構成なしの大きな誤差は表示上クリップ。")
            + "</details>"
        )

    html = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WOR-216 | 固定SMR界面を横切る斜め輻射拡散</title>
<style>
@font-face { font-family:"WOR216 JP"; src:url(data:font/woff2;base64,__FONT__) format("woff2");
  font-style:normal; font-weight:100 900; font-display:swap; }
:root { color-scheme: light; --ink:#172338; --sub:#516079; --line:#d7e0ea;
  --paper:#f5f8fc; --card:#fff; --blue:#285a8e; --red:#c64632; --violet:#6c5aa4; }
* { box-sizing:border-box; }
body { margin:0; background:var(--paper); color:var(--ink);
  font:16px/1.7 "WOR216 JP",system-ui,-apple-system,"Segoe UI",sans-serif; }
header { background:#142943; color:white; padding:2.7rem max(1rem,calc((100vw - 1160px)/2)); }
header h1 { font-size:clamp(1.65rem,3.4vw,2.75rem); line-height:1.25; margin:.2rem 0 .8rem; }
header p { margin:0; color:#dce8f4; max-width:62rem; }
.eyebrow { color:#a9d5fb; font-size:.83rem; font-weight:700; letter-spacing:.11em; }
nav { background:white; border-bottom:1px solid var(--line); position:sticky; top:0; z-index:3;
  display:flex; flex-wrap:wrap; justify-content:center; gap:.2rem 1.2rem; padding:.45rem 1rem; }
nav a { color:var(--blue); text-decoration:none; font-weight:650; font-size:.9rem; }
nav a:hover, a:hover { text-decoration:underline; }
main { max-width:1160px; padding:1.6rem 1rem 4rem; margin:auto; }
section { scroll-margin-top:4rem; margin:0 0 1.55rem; padding:1.4rem 1.6rem;
  background:var(--card); border:1px solid var(--line); border-radius:14px;
  box-shadow:0 3px 16px #13253a0a; }
h2 { margin:0 0 .75rem; font-size:1.4rem; line-height:1.35; }
h3 { margin:1.2rem 0 .5rem; font-size:1.08rem; }
p { margin:.65rem 0; } .muted, small { color:var(--sub); }
.lead { font-size:1.1rem; }
.cards { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.8rem; }
.card { border:1px solid var(--line); border-radius:10px; padding:.8rem 1rem; background:#f9fbfe; }
.card b { display:block; font-size:1.4rem; color:var(--blue); }
.card span { display:block; font-size:.88rem; color:var(--sub); }
.table-wrap { overflow-x:auto; }
table { border-collapse:collapse; width:100%; margin:.7rem 0; font-variant-numeric:tabular-nums; }
th,td { border-bottom:1px solid var(--line); padding:.55rem .65rem; text-align:left; vertical-align:top; }
thead th { background:#edf3f9; font-size:.9rem; white-space:nowrap; }
tbody tr:nth-child(even) { background:#f8fafc; }
td.num { text-align:right; white-space:nowrap; font-family:ui-monospace,SFMono-Regular,Consolas,monospace; }
code { background:#eef2f7; padding:.08rem .3rem; border-radius:4px; word-break:break-word; }
.formula { background:#edf3f9; border-left:4px solid var(--blue); padding:.7rem 1rem;
  overflow-x:auto; font-family:ui-monospace,SFMono-Regular,Consolas,monospace; }
.plot { margin:1rem 0; padding:.65rem; border:1px solid var(--line); border-radius:9px;
  background:white; }
.plot img { width:100%; height:auto; display:block; }
figcaption { font-size:.88rem; color:var(--sub); margin:.35rem .2rem .1rem; }
figcaption a { margin-left:.5rem; white-space:nowrap; }
details.case-panel { margin:.8rem 0; border:1px solid var(--line); border-radius:9px; overflow:hidden; }
details.case-panel summary { cursor:pointer; padding:.7rem 1rem; background:#edf3f9; }
details.case-panel summary span { float:right; color:var(--sub); font-size:.88rem; }
details.case-panel .plot { margin:.8rem; }
.note { background:#fff7e9; border-left:4px solid #e0a43a; padding:.6rem 1rem; }
.links { display:flex; gap:.45rem 1rem; flex-wrap:wrap; }
.license { font-size:.76rem; color:var(--sub); }
.license pre { white-space:pre-wrap; overflow-wrap:anywhere; }
a { color:#1c5f98; }
@media (max-width:700px) { .cards { grid-template-columns:1fr; } section { padding:1rem; }
  nav { position:static; justify-content:flex-start; } }
@media print { body { background:white; } nav { display:none; } section { break-inside:avoid; box-shadow:none; }
  details.case-panel > * { display:block !important; } }
</style></head><body>
<header><div class="eyebrow">WOR-216 · 追加Verification · 2026-12-10</div>
<h1>固定SMR界面を横切る斜め輻射拡散</h1>
<p>粗細境界に沿った勾配を加え、接線方向の再構成が精度と不要な法線fluxに与える影響を、uniform・SMRあり・SMRなしで比較した。</p>
</header>
<nav aria-label="ページ内目次"><a href="#summary">結論</a><a href="#setup">計算設定</a>
<a href="#orientation">初期場</a><a href="#results">誤差と収束</a>
<a href="#maps">誤差分布</a><a href="#flux">法線flux</a><a href="#provenance">再現資料</a></nav>
<main>
<section id="summary"><h2>最初に読む結果</h2>
<p class="lead">接線方向の再構成を有効にすると、接線のみのCase BではSMRの最終L1誤差が約22分の1になった。斜めのCase C・Dでもそれぞれ約2.1分の1、2.6分の1になった。</p>
<div class="cards"><div class="card"><b>約2次</b><span>Case B/C/DのSMR再構成ありで観測したglobal L1収束（最後の2解像度）</span></div>
<div class="card"><b>3.33×10<sup>−15</sup></b><span>採用runの最大相対Er総量変動</span></div>
<div class="card"><b>12/12</b><span>各runのNewton・FGMRES収束、retryなし</span></div></div>
<p class="note">斜めCase C・DのSMR誤差はuniform fine gridよりなお大きい。界面近傍の誤差が残るため、ここでの結果は「uniformと同精度」を意味しない。</p>
</section>
<section id="setup"><h2>計算設定と比較の成立条件</h2>
<div class="table-wrap"><table><tbody>
<tr><th>初期放射エネルギー</th><td><code>Er=1+0.05 cos(k·x)</code>。A: k=2π(1,0,0)、B: 2π(0,1,0)、C: 2π(1,1,0)、D: 2π(1,1,1)。各セルの初期値は厳密なcell average。</td></tr>
<tr><th>領域・境界</th><td>x,yは[0,1]の周期境界。A–Cのzは一様な薄い領域（長さ8/N、root 8 cells）。Dは[0,1]³。全セルは立方体。</td></tr>
<tr><th>固定SMR</th><td>0.25≤x≤0.75の全横断面を1段階refine。root N=32,64,128。uniform controlは各SMRの<strong>最細セル幅</strong>と同じ幅で全域を埋める。</td></tr>
<tr><th>MeshBlock</th><td>基本8³。DのN=128はMPI tag上限を避けるため16³。DのN=64では両サイズの数値解が丸め誤差内で一致。</td></tr>
<tr><th>時間</th><td>全条件で固定 Δt=0.00025を12 step、最終時刻 t=0.003。端数stepなし。</td></tr>
<tr><th>物理・solver</th><td>一定密度、一定opacity=4、固定flux limiter λ=1/3、radiation-only diffusion。gas motion、thermal exchange、radiation force、mixed-frame termsは無効。native Newton–FGMRES+MG、Newton/FGMRES thresholdとも1e−10。</td></tr>
<tr><th>比較する実装差</th><td>uniform、SMR接線再構成あり（現行default）、SMR接線再構成なし。SMRの差はruntime flagだけ。shared fine-face flux・係数・center distance・solver設定は同一。自動retryは無効化してログで確認。</td></tr>
</tbody></table></div>
<h3>参照解と誤差</h3>
<p>一定係数D=0.06245676208333333のFourier modeを使う。時間離散化誤差を空間誤差に混ぜないため、主比較はcontinuous-time解ではなく<strong>各実測Δtを用いた解析的backward-Euler解のcell average</strong>とする。</p>
<div class="formula">A<sub>n+1</sub> = A<sub>n</sub> / (1 + D |k|² Δt<sub>n</sub>)<br>
cell-average係数 = ∏<sub>active d</sub> sinc(k<sub>d</sub> Δx<sub>d</sub>/2)<br>
global L1 = Σ<sub>leaf cells</sub> |Er<sub>num</sub>−Er<sub>BE,avg</sub>| ΔV / ΣΔV</div>
</section>
<section id="orientation"><h2>Figure A · 波の向きと粗細境界</h2>
<p>白い破線がx=0.25,0.75の粗細境界。薄線が実際のMeshBlock配置、矢印が波数ベクトル方向。Bは境界に垂直な解析flux Fx=0の対照である。</p>
__FIG_A__
<details><summary>三次元Case Dのx–y、x–z断面を表示</summary>__FIG_A_D__</details>
</section>
<section id="results"><h2>Figure C · 空間誤差と収束</h2>
<p>下表は最細N=256（root N=128）のglobal volume-weighted absolute L1。右端は「再構成なし ÷ あり」で、1を超えるほど再構成による誤差低下が大きい。</p>
<div class="table-wrap"><table><thead><tr><th>Case</th><th>Uniform L1</th><th>SMRあり L1</th><th>SMRなし L1</th><th>改善倍率</th></tr></thead><tbody>__MATRIX_ROWS__</tbody></table></div>
<h3>観測次数（最細N=128→256）</h3>
<div class="table-wrap"><table><thead><tr><th>Case</th><th>Uniform</th><th>SMRあり</th><th>SMRなし</th></tr></thead><tbody>__ORDER_ROWS__</tbody></table></div>
__FIG_C__
<p>破線は2次の傾きの目安。C・DのSMRありは約1.94・1.95次だが、全域を最細にしたuniformより誤差は大きい。測定した3解像度より先の漸近次数は断定しない。</p>
</section>
<section id="maps"><h2>Figure B · 最終場と界面近傍の誤差</h2>
<p>各Caseの3行はuniform、SMR接線再構成あり、なし。左がEr、右が解析BE cell averageとの差。拡大図では小さい誤差を見えるように色範囲を狭めている。</p>
__CASE_PANELS__
<p>最細N=256で幅±2/Nrootの界面bandは領域体積の6.25%。このbandがglobal L1に占める割合はCのSMRあり約60%、DのSMRあり約56%で、誤差が界面に集中することが分かる。</p>
</section>
<section id="flux"><h2>Figure D · 接線Case Bの不要な法線flux</h2>
<p>解析的にはFx=0。下図はHDFの勾配から推定した値ではなく、<strong>最終stepで実際に採用されたfine subfaceの離散flux</strong>。左2枚はx=0.25の各subface、右は両界面・全zの面積重み付き平均絶対値である。</p>
__FIG_D__
<div class="table-wrap"><table><thead><tr><th>最細N</th><th>SMRあり：〈|Fx|〉/(DA|k|)</th><th>SMRなし：同左</th></tr></thead><tbody>__FLUX_ROWS__</tbody></table></div>
<p>再構成なしではsubfaceごとに正負が交互に現れ、signed net fluxだけを見ると相殺される。再構成ありの平均絶対fluxは解像度とともに減少する。</p>
</section>
<section id="provenance"><h2>数値健全性・再現資料・採用判断</h2>
<div class="table-wrap"><table><tbody>
<tr><th>保存性</th><td>採用runの最大相対Er総量drift：__ENERGY__。coarse/fineの実際の離散face fluxの最大絶対不一致：__FACE__（Δt×patch面積×DA|k|で規格化）。Bのほぼゼロのsigned flux同士による相対比は使用しない。</td></tr>
<tr><th>収束・正値性</th><td>全39採用runで12/12 stepのNewton・FGMRES収束、Newton 1回/step、retryなし。全最終Er&gt;0。N=64のD 8³/16³対照3本を含む。</td></tr>
<tr><th>失敗記録</th><td>D N=128の8³ブロック2本はMPI tag上限でstep前に失敗。16³で再実行し完走。失敗runは誤差図・表から除外し、ログとSlurm記録を保持。</td></tr>
<tr><th>固定source</th><td><code>54494e9ee31c8abf87e2a7b9429748516383dd5d</code>、src tree <code>62db17d416cd7f2e733b134d95f939a7c33746cf</code>。</td></tr>
<tr><th>隔離した検証source</th><td><code>2edabf29575d1d4a190538e7fe8aa62ff7d6d163</code>、src tree <code>238992be59402a7bff741f782707352baacd8264</code>。追加はpgenと読み取り専用flux診断。</td></tr>
<tr><th>binary SHA-256</th><td>ローカル <code>5488f4858fe27c696372c49d0daa553fa1d10dac0597d71655cf957d28c254c5</code><br>XD <code>180024b5bf49d298d466cb8bc09d6636262c3cad6b77194ef5ac3eb81ce917f3</code>。run別のinput/binary hashはsummary.csvとcommand.jsonに記録。</td></tr>
<tr><th>計算環境</th><td>ローカルN=32：GCC 15.2、1 MPI rank。XD N=64/128：GCC 8.5 + oneAPI MPI、通常16 ranks、D N=128のみ32 ranks。両者ともO3・double・MPI・double HDF。</td></tr>
</tbody></table></div>
<h3>ファイル</h3><p class="links"><a href="summary.csv">全runの指標CSV</a><a href="regional_errors.csv">領域別誤差CSV</a><a href="orders.csv">収束次数CSV</a><a href="caseB_subface_flux.csv">subface flux CSV</a><a href="slurm_jobs.psv">Slurm実行記録</a>
<a href="__GITHUB__">GitHubのscript・入力・報告</a></p>
<p>Raw HDF/ログ：<code>/home/kosuke/simulation/wor216_oblique_runs_20261210/</code>、XD <code>/work/mizutaniks/wor216_oblique_20261210/runs/</code>。このHTML内の図は埋め込み済みで、HTMLファイル単体でも表示できる。PDF・CSVリンクは同じresults directoryを一緒に共有した場合に使える。</p>
<p class="note">論文への採用候補は接線再構成の効果、C/Dの約2次収束、共通faceの保存性。既存Section 3.5 FigureとTeX、production solverは変更していない。採用形式は著者判断。</p>
<details class="license"><summary>埋め込みフォント Noto Sans JP のライセンス（SIL Open Font License）</summary><pre>__FONT_LICENSE__</pre></details>
</section></main></body></html>'''
    replacements = {
        "__FIG_A__": figure("figure_a_orientation.png", "Case A/B/Cの初期cell-average Er、波数方向、refined slabとMeshBlock配置。"),
        "__FIG_A_D__": figure("figure_a_caseD_3d_slices.png", "Case Dのx–yおよびx–z断面。両接線方向に勾配がある。"),
        "__MATRIX_ROWS__": "".join(matrix_rows),
        "__ORDER_ROWS__": "".join(order_rows),
        "__FIG_C__": figure("figure_c_spatial_convergence.png", "Uniform、SMRあり・なしのglobal L1と2次ガイド。"),
        "__CASE_PANELS__": "".join(panels),
        "__FIG_D__": figure("figure_d_tangential_spurious_flux.png", "Case Bの各subfaceのsigned Fxと面積重み付き平均絶対flux。"),
        "__FLUX_ROWS__": "".join(flux_rows),
        "__ENERGY__": f"{max_energy:.3e}",
        "__FACE__": f"{max_face:.3e}",
        "__GITHUB__": escape(GITHUB, quote=True),
        "__FONT__": font,
        "__FONT_LICENSE__": license_text,
    }
    for key, value in replacements.items():
        html = html.replace(key, value)
    OUTPUT.write_text(html + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
