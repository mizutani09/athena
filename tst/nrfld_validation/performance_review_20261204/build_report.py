#!/usr/bin/env python3
"""Build a static, offline-readable index for the archived WOR-183/187 figures."""

import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"


def load(name):
    return json.loads((FIG / name).read_text(encoding="utf-8"))


def fmt(value, digits=3):
    return f"{value:.{digits}f}"


matched = load("matched_physics_summary.json")
scaling = load("scaling_summary.json")
sample = load("sample_combined_summary.json")
nodes = [1, 5, 10, 20]

matched_rows = []
for n in nodes:
    data = {name: next(row for row in rows if row["nodes"] == n)
            for name, rows in matched.items()}
    hd, mhd, fld = data["HD"], data["MHD"], data["NR-FLD"]
    matched_rows.append(
        f"<tr><th scope='row'>{n}</th>"
        f"<td>{fmt(hd['seconds_per_step'])}</td>"
        f"<td>{fmt(mhd['seconds_per_step'])}</td>"
        f"<td>{fmt(fld['seconds_per_step'])}</td>"
        f"<td>{fmt(hd['weak_efficiency_percent'], 1)}%</td>"
        f"<td>{fmt(mhd['weak_efficiency_percent'], 1)}%</td>"
        f"<td>{fmt(fld['weak_efficiency_percent'], 1)}%</td>"
        f"<td>{fmt(fld['seconds_per_step']/hd['seconds_per_step'], 2)}×</td></tr>")

strong_rows = []
for case, variants in scaling["strong"].items():
    for variant, rows in variants.items():
        for row in rows:
            strong_rows.append(
                f"<tr><th scope='row'>{html.escape(case.title())}</th>"
                f"<td>{html.escape(variant.replace('_', ' '))}</td>"
                f"<td>{row['nodes']}</td><td>{row['ranks']}</td>"
                f"<td>{fmt(row['seconds_per_step'])}</td>"
                f"<td>{fmt(row['strong_efficiency_percent'], 1)}%</td></tr>")

sample_rows = []
for key, rows in sample.items():
    chosen = next(row for row in rows if row["nodes"] == 20)
    sample_rows.append(
        f"<tr><th scope='row'>{html.escape(key.replace('_', ' / '))}</th>"
        f"<td>{fmt(chosen['seconds_per_step'])}</td>"
        f"<td>{fmt(chosen['weak_efficiency_percent'], 1)}%</td>"
        f"<td>{chosen['fgmres_iterations_full_run']}</td>"
        f"<td>{chosen['max_true_residual']:.2e}</td></tr>")

page = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NR-FLD 計算性能・並列効率 | WOR-183/187</title>
<style>
:root{color-scheme:light;--ink:#173046;--sub:#516579;--blue:#11668a;--bg:#f3f6f9;--line:#dbe4eb;--mint:#e5f5ef;--amber:#fff3d5}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Noto Sans JP",sans-serif}
header{background:#12354b;color:#fff;padding:34px max(22px,calc((100vw - 1150px)/2)) 30px}header h1{margin:0;font-size:clamp(1.6rem,3vw,2.45rem);line-height:1.25}header p{max-width:800px;margin:9px 0 0;color:#d9e8f0}
nav{position:sticky;top:0;background:#fff;border-bottom:1px solid var(--line);z-index:2;display:flex;gap:20px;overflow:auto;padding:11px max(22px,calc((100vw - 1150px)/2));white-space:nowrap;font-size:.93rem}
nav a{color:var(--blue);text-decoration:none;font-weight:650}main{max-width:1194px;margin:auto;padding:28px 22px 65px}section{background:#fff;border:1px solid var(--line);border-radius:12px;padding:24px 27px;margin:0 0 22px;box-shadow:0 2px 12px #1530470b}
h2{margin:0 0 12px;font-size:1.45rem}h3{margin:22px 0 8px;font-size:1.08rem}p{margin:8px 0 12px}a{color:#075d85}small,.muted{color:var(--sub)}.lead{font-size:1.08rem}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:12px;margin:19px 0}.card{background:#f4f9fc;border:1px solid #dcebf2;border-radius:9px;padding:14px}.card b{display:block;font-size:1.55rem;line-height:1.25;color:#095775}.card span{font-size:.83rem;color:var(--sub)}
.callout{border-left:4px solid #3d9b79;background:var(--mint);padding:12px 15px;border-radius:4px;margin:17px 0}.caution{border-left-color:#bd842a;background:var(--amber)}
.figure{margin:18px 0 22px}.figure img{width:100%;height:auto;border:1px solid var(--line);border-radius:7px;background:#fff}.figure figcaption{font-size:.88rem;color:var(--sub);margin:7px 0}.links{display:flex;flex-wrap:wrap;gap:8px;margin-top:7px}.links a{border:1px solid #b6d5e3;border-radius:6px;padding:3px 9px;text-decoration:none;font-size:.84rem;background:#f7fbfd}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.9rem}th,td{border-bottom:1px solid var(--line);padding:8px 10px;text-align:right;white-space:nowrap}thead th{background:#edf3f7;color:#314c5d}th:first-child,td:first-child{text-align:left}tbody tr:hover{background:#f7fafc}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:17px}.grid>div{background:#f7fafc;border:1px solid var(--line);border-radius:8px;padding:12px 15px}.grid h3{margin-top:0}ul{padding-left:1.3em}li{margin:5px 0}code{font-size:.88em;background:#edf3f7;border-radius:3px;padding:1px 4px}footer{color:var(--sub);font-size:.84rem;padding-top:6px}
@media(max-width:650px){section{padding:20px 16px}main{padding:19px 12px 45px}header{padding:30px 18px}nav{padding:10px 16px}}
</style>
</head>
<body>
<header><h1>NR-FLD 計算性能と並列効率</h1><p>XD2000 における WOR-183/185/187 の完了済み計測を、論文用図と実測条件に沿って閲覧するための索引。2026-12-04 作成。</p></header>
<nav aria-label="ページ内メニュー"><a href="#summary">要点</a><a href="#mhdplusfld">MHD+FLD の倍率</a><a href="#matched">HD/MHD/FLD</a><a href="#applications">3D ケース</a><a href="#tuning">最適化</a><a href="#profile">内訳・メモリ</a><a href="#sources">出典・注意点</a></nav>
<main>
<section id="summary"><h2>要点</h2><p class="lead">64³ セル/MeshBlock・rank の table-free sample では、20 ノード時の NR-FLD weak efficiency は <b>80.78%</b>、HD に対する時間は <b>13.38 倍/step</b>。3D collapse と convection の結果は別の強スケーリング試験として示す。</p>
<div class="cards"><div class="card"><b>94.14%</b><span>HD weak efficiency / 20 nodes</span></div><div class="card"><b>96.51%</b><span>MHD weak efficiency / 20 nodes</span></div><div class="card"><b>80.78%</b><span>NR-FLD weak efficiency / 20 nodes</span></div><div class="card"><b>13.38×</b><span>NR-FLD / HD time per step / 20 nodes</span></div></div>
<div class="callout caution">この HTML は過去に測定したバイナリ・入力の結果を整理したもの。WOR-114 の統合 application ソースで性能を再測定した結果ではない。Lis の試行も含まない。</div>
<p>同一ノード数での <b>step 時間</b>と、1 ノード基準の <b>並列効率</b>を区別する。sample は weak scaling（ノードとともに全セル数増加）、collapse/convection は固定 3D restart の strong scaling（全セル数固定）。</p></section>
<section id="mhdplusfld"><h2>「MHD に FLD を加えると何倍か」への回答</h2><p class="lead">同じ smooth periodic 64³ セル・１ MPI rank・gamma-law EOS の直接比較では、<b>MHD+FLD は MHD の 4.59 倍の step 時間</b>だった。</p>
<div class="scroll"><table><thead><tr><th>同一問題の構成</th><th>中央値 s/step</th><th>MHD 比</th></tr></thead><tbody><tr><th scope="row">MHD（FLD なし）</th><td>0.122868</td><td>1.00×</td></tr><tr><th scope="row">MHD+FLD（FGMRES baseline）</th><td>0.564054</td><td>4.59×</td></tr></tbody></table></div>
<p>どちらも同じ VL2/PLM、固定 timestep、gamma-law EOS、64³ セルの MeshBlock を使い、磁場は <code>B=(√3,1,0)</code>。７回の交互実行の中央値で、初回 warm-up step は除く。FLD は FGMRES baseline、最大 true residual は 1.17e-10。この倍率は <a href="notes/wor183_paper64_table_simd_20261127.md">WOR-183 の「Can NR-FLD reach five times the HD cost?」</a> にある job 350599 の直接測定値。</p>
<div class="callout caution">一般的な定数ではない。これは１ rank の smooth table-free 問題であり、3D collapse・convection、table EOS/opacity、大規模並列での MHD+FLD 倍率を測ったものではない。下の主図で 20 ノードの FLD/MHD は 0.967093/0.180085 ≈ 5.37 倍だが、FLD 行は<b>磁場なしの HD+FLD</b>。この 5.37 倍を「MHD に FLD を追加した費用」とは呼ばない。</div>
<h3>EOS 表を共通にした試験はあるか</h3><p>job 350313 では３つの独立ビルドが同じ production EOS 表と 64³ セルの入力を使用した。FLD 側のみ production opacity 表も参照する。１ rank・５回試行の中央値は次のとおり。</p>
<div class="scroll"><table><thead><tr><th>構成</th><th>EOS 表</th><th>Opacity 表</th><th>s/step</th><th>表 EOS MHD 比</th></tr></thead><tbody><tr><th scope="row">HD</th><td>あり</td><td>なし</td><td>0.37377</td><td>—</td></tr><tr><th scope="row">MHD</th><td>あり</td><td>なし</td><td>0.39973</td><td>1.00×</td></tr><tr><th scope="row">HD+FLD</th><td>あり</td><td>あり</td><td>1.08780</td><td>2.72×</td></tr></tbody></table></div>
<p>ここで 2.72 倍は<b>磁場なしの HD+FLD / MHD</b>であり、MHD+FLD の直接倍率ではない。MHD に放射を含めない対照計算で opacity 表を参照しても物理的意味はない。必要なのは <b>MHD と MHD+FLD の両方を同じ EOS 表・磁場・格子・時間刻みで走らせ、FLD 側だけで opacity 表を使う</b>追加の対照試験。3D collapse の MHD+FLD 実行には一致する MHD-only 計時がない。数値・メモリ・実行条件は <a href="notes/wor183_paper64_table_simd_20261127.md">WOR-183 table 比較メモ</a>を参照。</p></section>
<section id="matched"><h2>HD / MHD / NR-FLD：同じ配置の sample 比較</h2><p>1・5・10・20 ノード、112 MPI ranks/ノード、各 rank に 64³ セルの MeshBlock を１個配置。各点は M-test-a で 30 cycle を３回実行し、初回を除いた step 時間の中央値。FLD は FMG predictor、FGMRES fallback、MG 2+2、inner tolerance 1e-5 の選択済み sample 設定。</p>
<figure class="figure"><img src="figures/matched_physics_weak_20261129.svg" alt="HD、MHD、NR-FLDのrank当たり更新速度と1ノード基準weak efficiencyを1、5、10、20ノードで比較"><figcaption>論文用の主図案。左は rank 当たり更新速度、右は 1 ノード基準の weak efficiency。誤差棒は反復実行の範囲。</figcaption><div class="links"><a href="figures/matched_physics_weak_20261129.pdf">PDF</a><a href="figures/matched_physics_weak_20261129.png">PNG</a><a href="figures/caption_matched_physics_20261129.md">Caption</a><a href="figures/hdmhd_matched_weak_runs.csv">HD/MHD CSV</a><a href="figures/sample_combined_weak_runs.csv">FLD CSV</a><a href="figures/matched_physics_summary.json">集計 JSON</a></div></figure>
<div class="scroll"><table><thead><tr><th scope="col">Nodes</th><th>HD s/step</th><th>MHD s/step</th><th>FLD s/step</th><th>HD E<sub>weak</sub></th><th>MHD E<sub>weak</sub></th><th>FLD E<sub>weak</sub></th><th>FLD / HD</th></tr></thead><tbody>__MATCHED_ROWS__</tbody></table></div>
<p class="muted">E<sub>weak</sub> = T(1 node) / T(N nodes)。HD/MHD は断熱 EOS、FLD は磁場なしの HD+FLD の別 physics build。比較対象のセル配置と計測窓は揃えているが、磁場・演算内容は同じではない。</p></section>
<section id="applications"><h2>3D protostellar collapse と convection</h2><p>固定 restart の strong scaling。sample との weak efficiency を直接比較しない。collapse は 64→224→560 ranks、convection は 112→560 ranks。各値は２回の最大 rank step 時間の中央値。</p>
<figure class="figure"><img src="figures/strong_scaling_3d_draft.svg" alt="3D collapseとconvectionの固定問題サイズでのrank数別step時間およびstrong efficiency"><figcaption>3D 強スケーリング図案。collapse の face-fast は 560 ranks で control の 1.502 → 1.214 s/step（約 19% 短縮）。</figcaption><div class="links"><a href="figures/strong_scaling_3d_draft.pdf">PDF</a><a href="figures/strong_scaling_runs.csv">実測 CSV</a><a href="notes/wor183_three_case_efficiency_20261129.md">３ケース詳細</a></div></figure>
<div class="scroll"><table><thead><tr><th>Case</th><th>Variant</th><th>Nodes</th><th>Ranks</th><th>s/step</th><th>E<sub>strong</sub></th></tr></thead><tbody>__STRONG_ROWS__</tbody></table></div><p class="muted">E<sub>strong</sub> = T(R<sub>0</sub>)/T(R) × R<sub>0</sub>/R。64-rank collapse は１ノードの一部を使用するが、ノード課金は１ノード分。後の table-EOS/opacity 転用試験では sample 専用の inner tolerance 緩和による追加の高速化は確認されなかった。</p></section>
<section id="tuning"><h2>sample の設定探索と精度ゲート</h2><p>同じ 20 ノードでもレイアウトと FGMRES inner tolerance によって効率が変わる。下表は選択過程を示し、主図の FLD 行は <b>compact / 1e-5</b> に対応する。FMG/MGI の 2+2 smoothing は減らしていない。</p>
<figure class="figure"><img src="figures/sample_combined_weak_20261129.svg" alt="sampleでの元の配置とcompact配置、FGMRES inner toleranceの組み合わせ別weak scaling"><figcaption>sample 設定の A/B 図。主図への採用は compact / 1e-5。</figcaption><div class="links"><a href="figures/sample_combined_weak_20261129.pdf">PDF</a><a href="figures/sample_combined_weak_runs.csv">実測 CSV</a><a href="figures/sample_combined_summary.json">集計 JSON</a><a href="figures/caption_sample_combined_20261129.md">Caption</a></div></figure>
<div class="scroll"><table><thead><tr><th>20-node variant</th><th>s/step</th><th>E<sub>weak</sub></th><th>FGMRES iters</th><th>最大 true residual</th></tr></thead><tbody>__SAMPLE_ROWS__</tbody></table></div>
<div class="callout">20 ノードの full-volume 比較では 1e-8 → 1e-5 の inner tolerance 変更による最大場スケール相対差は 1.14e-12。質量ドリフト 2.91e-12、ガス＋放射全エネルギードリフト約 3.13e-10。1/20 ノードの checkpoint restart 比較も通過。これらは sample の結果であり、3D application の長期的な同等性を証明しない。</div>
<p>３回反復の５ノード application A/B では、collapse は 1.394936 → 1.418282 s/step、convection は 0.556418 → 0.557359 s/step。inner tolerance 緩和の速度利得は確認できなかった。<a href="notes/wor187_results_README.md">WOR-187 完了結果</a>と<a href="notes/wor187_source_handoff_20261130.md">実行ソース引き継ぎ</a>を参照。</p></section>
<section id="profile"><h2>陰解法の内訳・メモリ・残る課題</h2><div class="grid"><div><h3>Convection、112 ranks</h3><p>計測付き 30-cycle run で Newton solve 36.09 s、linear solve 26.86 s、FGMRES 18.94 s、MG V-cycle 17.07 s。MG 前処理は FGMRES 内 15.51 s。boundary receive routine は 6.14 s・約 509 万 call/rank（失敗した polling を含む）。</p></div><div><h3>Collapse、64 ranks</h3><p>計測付き 10-cycle run で Newton solve 84.36 s、linear solve 60.01 s、FGMRES 54.03 s。FGMRES operator 31.23 s のうち local cell matvec が 24.45 s、face-moment 同期が 5.12 s。</p></div><div><h3>メモリと cache</h3><p>64³ sample の Slurm MaxRSS は５ノード試験で中央値 655.3 MiB/rank。FGMRES basis の計算上の確保量は約 50 MiB/rank。削除済みの未使用 Newton 配列は約 24.3 MiB/rank 相当。HBM 帯域飽和は hardware counter で確認できていない。</p></div></div>
<div class="callout caution">計測付き run の親子時間は重複するため合算しない。計測の負荷も含む。生の性能比には上の計測なし job の CSV/JSON を用いる。</div>
<p><a href="notes/wor183_implicit_hotspots_20261129.md">詳細な callsite 計測</a> · <a href="notes/wor183_remaining_headroom_20261129.md">cache/メモリと改善余地</a> · <a href="notes/wor183_hbm_cache_literature_20261128.md">XD2000/HBM 調査</a> · <a href="notes/wor183_architecture_algorithm_followup_20261129.md">候補の採否</a></p></section>
<section id="sources"><h2>出典、再現、図の使い方</h2><ul><li>このフォルダの <code>figures/</code> は元の WOR-183 paper-scaling draft 一式、<code>notes/</code> は WOR-183/187 の主要 Markdown をコピーしたもの。<a href="source_files.sha256">SHA-256 一覧</a>で内容を確認できる。</li><li>図を再生成するスクリプトと CSV/JSON は <a href="figures/README.md">図パッケージ README</a>から辿れる。主図候補は <code>matched_physics_weak_20261129.svg</code>。初期の２回反復図 <a href="figures/weak_scaling_64cube_draft.svg">weak_scaling_64cube_draft.svg</a> は歴史的な案として保管。</li><li>図の性能値は複数の凍結実行バイナリに対応する。<a href="notes/wor187_source_handoff_20261130.md">source/binary/input SHA と XD job</a>を照合する。統合 application tree の commit や新しい Lis backend の速度として再帰属しない。</li><li>比較文献と benchmark 条件の違いは <a href="notes/wor183_paper64_table_simd_20261127.md">Athena++、FLD、M1 比較メモ</a>を参照。Athena++ 論文の効率は別 hardware・基準ノード・問題設定なので、この図のデータ点ではない。</li></ul><footer>Generated locally by <a href="build_report.py">build_report.py</a> from archived JSON. All images and styles are local; ネットワーク接続なしで閲覧可能。</footer></section>
</main></body></html>
"""

page = page.replace("__MATCHED_ROWS__", "\n".join(matched_rows))
page = page.replace("__STRONG_ROWS__", "\n".join(strong_rows))
page = page.replace("__SAMPLE_ROWS__", "\n".join(sample_rows))
(ROOT / "index.html").write_text(page, encoding="utf-8")
print(ROOT / "index.html")
