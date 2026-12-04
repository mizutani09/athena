#!/usr/bin/env python3
"""Render a standalone HTML report for WOR-199 scaling and collapse pilots."""
from __future__ import annotations

import csv
from collections import defaultdict
from html import escape
import json
import math
from pathlib import Path
from statistics import median

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "tst/nrfld_solver_poc"
OUT = REPO / "doc/nrfld_lis_performance_and_collapse_20261201.html"


def rows(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(headers, data):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) +
                   "</tr>" for row in data)
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def scaling_chart(groups, label):
    colors = {"hd": "#208866", "mhd": "#2564aa", "hd_fld": "#db8325",
              "mhd_fld": "#b34b68"}
    pts = []
    for case in colors:
        samples = [(p, median(float(r["seconds_per_step"]) for r in groups[("mg", case, p)]))
                   for p in (1, 2, 4)]
        point = " ".join(f"{100+300*math.log2(p):.1f},{385-145*(math.log10(v)+1.6):.1f}"
                         for p, v in samples)
        pts.append(f"<polyline points='{point}' fill='none' stroke='{colors[case]}' "
                   "stroke-width='3.5'/>")
        for p, v in samples:
            x = 100+300*math.log2(p)
            y = 385-145*(math.log10(v)+1.6)
            pts.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='5' fill='{colors[case]}'/>")
        case_label = case.upper().replace("_", "+")
        pts.append(f"<text x='725' y='{64+31*list(colors).index(case)}' fill='{colors[case]}'>{case_label}</text>")
    grid = []
    for value in (0.03, 0.1, 0.3, 1, 3):
        y = 385-145*(math.log10(value)+1.6)
        grid.append(f"<line x1='100' x2='700' y1='{y:.1f}' y2='{y:.1f}' stroke='#dae4e5'/>"
                    f"<text x='30' y='{y+5:.1f}'>{value}</text>")
    for p in (1, 2, 4):
        x = 100+300*math.log2(p)
        grid.append(f"<text x='{x-5:.1f}' y='414'>{p}</text>")
    return (f"<svg viewBox='0 0 900 455' role='img' aria-label='{escape(label)}'>"
            + "".join(grid+pts) + "<text x='350' y='448'>MPI ranks</text>"
            "<text x='20' y='22'>seconds/step (log scale)</text></svg>")


def main():
    data = rows("wor199_performance_20261201.csv")
    groups = defaultdict(list)
    for r in data:
        groups[(r["solver"], r["case"], int(r["ranks"]))].append(r)
    expected = [("mg", c, p) for c in ("hd", "mhd", "hd_fld", "mhd_fld")
                for p in (1, 2, 4)]
    expected += [(s, c, p) for s in ("native_fgmres", "lis_fgmres_mg")
                 for c in ("hd_fld", "mhd_fld") for p in (1, 2, 4)]
    if any(key not in groups for key in expected):
        raise ValueError("Performance matrix is incomplete")
    physics = []
    for c in ("hd", "mhd", "hd_fld", "mhd_fld"):
        vals = [median(float(r["seconds_per_step"]) for r in groups[("mg", c, p)])
                for p in (1, 2, 4)]
        share = median(float(r["implicit_fld_fraction_rank_mean"])
                       for r in groups[("mg", c, 4)]) if "fld" in c else 0
        physics.append((c.upper().replace("_", "+"), *(f"{v:.4f}" for v in vals),
                        f"{100*vals[0]/(4*vals[2]):.1f}%",
                        f"{100*share:.1f}%" if share else "—"))
    weak_data = rows("wor199_performance_weak_20261201.csv")
    weak_groups = defaultdict(list)
    for r in weak_data:
        weak_groups[(r["solver"],r["case"],int(r["ranks"]))].append(r)
    weak_rows = []
    for c in ("hd", "mhd", "hd_fld", "mhd_fld"):
        vals = [median(float(r["seconds_per_step"]) for r in weak_groups[("mg",c,p)])
                for p in (1,2,4)]
        example = weak_groups[("mg",c,4)][0]
        weak_rows.append((c.upper().replace("_", "+"),*(f"{v:.4f}" for v in vals),
                          f"{100*vals[0]/vals[2]:.1f}%",
                          example["newton_iterations_total"] or "—"))
    solvers = []
    for c in ("hd_fld", "mhd_fld"):
        for s in ("mg", "native_fgmres", "lis_fgmres_mg"):
            vals = [median(float(r["seconds_per_step"]) for r in groups[(s, c, p)])
                    for p in (1, 2, 4)]
            sample = groups[(s, c, 4)][0]
            solvers.append((c.upper().replace("_", "+"), s,
                            *(f"{v:.4f}" for v in vals),
                            sample["linear_iterations"] or "—",
                            f"{float(sample['field_scaled_difference_vs_mg']):.2e}"))
    same_data = rows("wor199_performance_same_binary_20261201.csv")
    same_groups = defaultdict(list)
    for r in same_data:
        same_groups[(r["solver"], r["case"], int(r["ranks"]))].append(r)
    same_rows = []
    for c in ("hd_fld", "mhd_fld"):
        for s in ("mg", "native_fgmres", "lis_fgmres_mg"):
            vals = [median(float(r["seconds_per_step"]) for r in same_groups[(s,c,p)])
                    for p in (1,2,4)]
            same_rows.append((c.upper().replace("_", "+"), s,
                              *(f"{v:.4f}" for v in vals)))
    weak_solver_data = rows("wor199_performance_weak_solvers_20261201.csv")
    weak_solver_groups = defaultdict(list)
    for r in weak_solver_data:
        weak_solver_groups[(r["solver"], r["case"], int(r["ranks"]))].append(r)
    weak_solver_rows = []
    for s in ("mg", "native_fgmres", "lis_fgmres_mg"):
        vals = [median(float(r["seconds_per_step"])
                       for r in weak_solver_groups[(s,"hd_fld",p)])
                for p in (1,2,4)]
        sample = weak_solver_groups[(s,"hd_fld",4)][0]
        weak_solver_rows.append((s, *(f"{v:.4f}" for v in vals),
                                 f"{100*vals[0]/vals[2]:.1f}%",
                                 sample["linear_iterations"] or "—",
                                 sample["max_true_linear_residual"] or "—"))
    collapse = json.loads((DATA / "wor199_collapse_nonmag_20261201.json").read_text())
    ideal = json.loads((DATA / "wor199_ideal_mhd_collapse_20261201.json").read_text())
    ideal10 = json.loads((DATA / "wor199_ideal_mhd_collapse_10step_20261201.json").read_text())
    attempts = rows("wor199_collapse_attempts_20261201.csv")
    cr = collapse["runs"]["nonmag"]
    collapse_rows = []
    for label in ("native_fgmres", "lis_fgmres_mg"):
        r = cr[label]
        collapse_rows.append((label, "2/2", r["linear_calls"], r["linear_iterations"],
                              f"{r['max_true_linear_residual']:.2e}",
                              f"{r['elapsed_seconds']:.2f}",
                              "2e-8 + inexact cap 1e-7" if label.startswith("native")
                              else "1e-6 exploratory"))
    attempt_rows = [(r["case"], r["lis_tolerance"], r["max_iterations"],
                     r["reason"], r["lis_iterations"] or "—") for r in attempts]
    ideal_rows = []
    for label in ("native_fgmres", "lis_fgmres_mg"):
        r = ideal["runs"][label]
        ideal_rows.append((label, "/".join(map(str,r["newton_iterations"])),
                           r["linear_solves"], r["linear_iterations"],
                           f"{r['max_true_linear_residual']:.2e}",
                           f"{r['elapsed_seconds']:.2f}"))
    ideal10_rows = []
    for label in ("native_fgmres", "lis_fgmres_mg"):
        r = ideal10["runs"][label]
        ideal10_rows.append((label, "10/10", r["linear_solves"],
                             r["linear_iterations"],
                             f"{r['max_true_linear_residual']:.2e}",
                             f"{r['elapsed_seconds']:.2f}"))
    html = f"""<!doctype html><html lang='ja'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>NR-FLD solver: 性能・構成・collapse 試験</title>
<style>
body{{font-family:system-ui,-apple-system,'Noto Sans JP',sans-serif;background:#f4f7f7;color:#172c34;margin:0;line-height:1.65}}
main{{max-width:1120px;margin:auto;padding:36px 22px 70px}}h1{{font-size:2.15rem;line-height:1.3}}
h2{{border-bottom:2px solid #b9cfd0;padding-bottom:7px;margin-top:44px}}h3{{margin-top:27px}}
.lead{{font-size:1.12rem}}.box{{background:white;border:1px solid #d8e3e3;border-radius:12px;padding:22px;margin:20px 0}}
.note{{border-left:5px solid #db8325;background:#fff9ed;padding:12px 17px;margin:18px 0}}
.good{{border-left:5px solid #208866;background:#f0faf5;padding:12px 17px;margin:18px 0}}
.flow{{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:20px 0}}
.flow span{{background:#e4f0f0;border:1px solid #b9d7d7;border-radius:9px;padding:11px 14px;font-weight:600}}
.flow b{{color:#62838b}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #e0e9e9;white-space:nowrap}}
th{{background:#e9f2f2}}tr:nth-child(even){{background:#f8fbfb}}.scroll{{overflow:auto}}
svg{{width:100%;height:auto;font:15px system-ui}}a{{color:#175b90}}code{{background:#e8eeee;padding:2px 5px;border-radius:4px}}
small,.small{{color:#526a71}}.legend{{display:flex;gap:15px;flex-wrap:wrap}}
</style></head><body><main>
<h1>NR-FLD solver：構成、HD/MHD性能、collapse試験</h1>
<p class='lead'>WOR-194/199の独立実験。2026-12-01。周期3Dの64³格子でsolver A/Bと1・2・4 rankの強スケーリングを測り、表EOSの初期collapse 2 stepを検証した。</p>
<div class='note'>論文用WOR-114のソースと計算は変更していない。ここに示すローカル数値は予備計測であり、WOR-183/187のXD2000 20ノード結果とは別のソース・規模・計算機である。</div>
<h2>1. Solverの接続</h2>
<div class='box'><div class='flow'><span>HD/MHD明示更新</span><b>→</b><span>後段FLD opacity</span><b>→</b><span>Newton残差と7点Schur系</span><b>→</b><span>MG / 内製FGMRES+MG / uniform PCG / Lis USER</span><b>→</b><span>Newton line search・真残差受理</span></div>
<p>Lis USERのmatrix-free演算子は既存の補正境界通信とSchur係数を使う。実系のLis前処理はnone、Jacobi、MG V-cycleで、MGはLis FGMRESに接続する。ILUとAMGはtoy CSRでのみ試験済み。外側Newtonの受理と線形残差は別に確認する。</p>
<p>入力スイッチとデータの流れは<a href='nrfld_solver_architecture_and_performance_20261201.md'>構成資料</a>を参照。</p></div>
<h2>2. HD/MHDとFLDの強スケーリング</h2>
<p>64³ cells、16³ MeshBlocks、2 warm-up + 12 measured steps、2回反復、4物理構成。同じ問題サイズをrank間で分割。秒/stepはrank最大時間、割合はrank平均の排他的計時。</p>
<div class='box'>{scaling_chart(groups,'Fixed 64 cubed total cells: strong scaling')}</div>
{table(['Physics','1 rank s/step','2 ranks','4 ranks','4-rank efficiency','Implicit FLD share at 4 ranks'],physics)}
<div class='note'>HD/MHDのみの測定窓は0.39–3.51秒で短い。FLDの窓は全件10秒以上。放射移流と共有Riemann/source処理はexplicit側に含まれるので、implicit FLD割合は放射全体の割合ではない。</div>
<p>XD2000で以前確立した別の64³ cells/rank弱スケーリングでは、1→20ノード効率がHD 94.14%、MHD 96.51%、選択したFLD 80.78%だった。出典は<a href='https://linear.app/work-on-fld/issue/WOR-187'>WOR-187</a>と<a href='https://linear.app/work-on-fld/issue/WOR-183'>WOR-183</a>。今回の強スケーリングと数値を混ぜない。</p>
<h3>今回のローカル弱スケーリング</h3><p>1 rankあたり64³セルを固定し、領域と総セル数を1→2→4倍へ増やした。2反復・全24件成功。弱効率は同じ物理構成の1 rank時間を各rank時間で割った値。</p>
<div class='box'>{scaling_chart(weak_groups,'64 cubed cells per rank: weak scaling')}</div>
{table(['Physics','1 rank s/step','2 ranks','4 ranks','4-rank weak efficiency','Newton iterations at 4 ranks'],weak_rows)}
<p class='small'>HD/MHDのみの窓は短い。FLD構成のNewton総反復は各rankで33回。HD+FLDのrank平均`fld_solve`は1→2→4 ranksで約2.63→3.30→5.25秒/step。rank間の同フェーズ時間差は4 ranksでも約0.01秒/step。MG内部計時がないため増分の内訳は未確定。<a href='../tst/nrfld_solver_poc/wor199_performance_weak_20261201.csv'>24 raw rows</a>。</p>
<h2>3. 同一周期問題のsolver比較</h2>
<p>内製FGMRESとLis FGMRESはどちらもMG 1 V-cycle前処理、線形相対残差要求1e-10。両者とも40線形solve・266総反復で成功した。MG以外は各rank 1回の予備測定。</p>
{table(['Physics','Solver','1 rank s/step','2 ranks','4 ranks','Linear iterations','Max final-field diff vs MG'],solvers)}
<div class='good'>内製FGMRES/LisとMGの最終場の成分スケール差は最大8.1×10⁻¹⁶。Lisで独立検査した真Schur相対残差は最大7.65×10⁻¹¹。</div>
<h3>同一バイナリでのA/B</h3><p>Lis対応バイナリをMG・内製FGMRES・Lis USERの3経路で共用した単回測定。コンパイル差を除いても、Lisはこの6条件すべてで内製FGMRESより9–22%短時間だった。MGとの差は小さい条件もあり、順位の確定には反復測定が必要。</p>
{table(['Physics','Solver','1 rank s/step','2 ranks','4 ranks'],same_rows)}
<p class='small'>詳細は<a href='../tst/nrfld_solver_poc/wor199_performance_20261201.csv'>最初の36 raw rows</a>と<a href='../tst/nrfld_solver_poc/wor199_performance_same_binary_20261201.csv'>同一バイナリ18 rows</a>、各JSONメタデータ。</p>
<h3>HD+FLD弱スケーリングでのsolver比較</h3><p>64³ cells/rank、12測定step、同一Lis対応バイナリ。MGは2回の中央値、内製FGMRESとLisは各1回。弱効率は1 rank時間÷4 rank時間。</p>
{table(['Solver','1 rank s/step','2 ranks','4 ranks','4-rank weak efficiency','Linear iterations','Max true Schur residual'],weak_solver_rows)}
<p>両FGMRES経路は各rankでNewton総33回・線形40 solve/266 iterations。MGとの最終場の成分スケール差は6.07×10⁻¹⁶以下。Lisの絶対時間は短いが弱効率は内製FGMRESとほぼ同等で、単回測定から優劣は確定しない。<a href='../tst/nrfld_solver_poc/wor199_performance_weak_solvers_20261201.csv'>30 raw rows</a>。</p>
<h2>4. 表EOS collapse：非磁化の初期2 step</h2>
<p>Tomida EOS、Semenov opacity、自己重力、adaptive refinement、32³ root、2 MPI ranks。同一Lis対応バイナリにWOR-112の磁気エネルギー修正を隔離コピーへ適用した。B=0なので修正項はゼロ。入力は同じ物理条件でsolverだけを変更した。</p>
{table(['Solver','Newton converged','Linear solves','Linear iterations','Max true linear residual','Whole-run wall s','Inner condition'],collapse_rows)}
<p>Lisの1e-6探索点ではNewton回数がnativeの各2回に対し3回・4回となり、最終場の成分スケール差は{collapse['comparisons']['nonmag']['max_field_scaled_difference']:.2e}。最終物理時刻差は{collapse['comparisons']['nonmag']['final_time_absolute_difference']:.2e} code units。短い2 stepの全体時間には起動・出力・診断が入る。</p>
<h3>失敗と範囲</h3>
{table(['試行','Lis tolerance','Maxiter','結果','Lis iteration log'],attempt_rows)}
<div class='note'>Lis 2e-8/300、2e-8/600、1e-7/300は2番目の線形系で反復上限。nativeの2e-8要求はその系を5.73e-8でinexact受理した。Lis 1e-6の成功は同一線形精度の勝利を意味しない。回転・磁化の表EOS collapseはPGenの明示的なB=0ガードで開始前に拒否され、ガードは外していない。</div>
<h3>理想EOSの回転・磁化collapse smoke</h3><p>別の既存入力でB0=1.29×10⁻⁴ Gと回転を有効にし、32³ root・16³ blocks・2 ranks・2 stepsを実行。native/Lisは同じバイナリ・同じ物理入力で両方成功した。非線形閾値は1e-3のsmoke設定である。</p>
{table(['Solver','Newton iterations','Linear solves','Linear iterations','Max true linear residual','Whole-run wall s'],ideal_rows)}
<p>最終場の成分スケール差は{ideal['max_field_scaled_difference']:.2e}。実行が数秒なので時間の順位は評価しない。<a href='../tst/nrfld_solver_poc/wor199_ideal_mhd_collapse_20261201.json'>実行・SHA記録</a>。</p>
<h3>理想EOSの回転・磁化collapse：10 step追試</h3><p>同じ隔離バイナリを再使用して初期区間を10 stepへ延長。全stepで両solverはNewton 2反復で収束し、線形真残差も要求1e-8以内だった。</p>
{table(['Solver','Newton converged','Linear solves','Linear iterations','Max true linear residual','Whole-run wall s'],ideal10_rows)}
<p>最終場の成分スケール差は{ideal10['max_field_scaled_difference']:.2e}。数秒の単回試験なので速度の順位は判定しない。<a href='../tst/nrfld_solver_poc/wor199_ideal_mhd_collapse_10step_20261201.json'>入力・ログ・バイナリSHA</a>。</p>
<p>詳細・SHA・再現コマンドは<a href='../tst/nrfld_solver_poc/wor199_collapse_nonmag_20261201.json'>collapse JSON</a>、<a href='../tst/nrfld_solver_poc/wor199_collapse_attempts_20261201.csv'>試行表</a>、<a href='nrfld_solver_architecture_and_performance_20261201.md'>構成資料</a>。</p>
<p><a href='nrfld_lis_collapse_solver_matrix_20261201.html'>全Lis法・前処理のcollapse比較と50 step追試</a>に、成功条件と失敗理由を分けて整理した。</p>
<h2>5. 判断</h2><p>均一周期3DではMGとLis FGMRES+MGがともに動き、同じ反復数・場に達した。表EOS collapseの厳しい線形系ではLisの既定条件が失敗し、より緩い1e-6で初期2 stepだけ通過した。理想EOSの磁化collapseは10 stepの早期区間を両経路が通過した。collapseや本番AMRの推奨solver変更には、より長い区間、同じ線形・非線形精度、反復測定、保存性とrestartの照合が必要。</p>
<footer class='small'>Generated from committed CSV/JSON by <code>tst/nrfld_solver_poc/render_wor199_performance.py</code>.</footer>
</main></body></html>"""
    OUT.write_text(html)
    print(OUT)


if __name__ == "__main__":
    main()
