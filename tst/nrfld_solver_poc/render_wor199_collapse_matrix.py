#!/usr/bin/env python3
"""Render the archived collapse solver matrix as a standalone HTML report."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "tst/nrfld_solver_poc"
OUT = REPO / "doc/nrfld_lis_collapse_solver_matrix_20261201.html"


def load(name):
    return json.loads((DATA / f"wor199_collapse_matrix_{name}_20261201.json").read_text())


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}g}"


def table(headers, rows):
    h = "".join(f"<th>{escape(str(x))}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row)
                + "</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"


def chart(rows, title):
    max_time = max(x["elapsed_seconds"] for x in rows)
    elements = []
    for i, row in enumerate(rows):
        y = 30+i*51
        width = 535*row["elapsed_seconds"]/max_time
        color = "#b65e5a" if row["case"].startswith("native") else (
            "#3b739b" if "fgmres" in row["case"] else "#2b947a")
        elements += [f"<text x='8' y='{y+20}'>{escape(row['case'])}</text>",
                     f"<rect x='270' y='{y}' width='{width:.1f}' height='28' fill='{color}' rx='4'/>",
                     f"<text x='{278+width:.1f}' y='{y+20}'>{row['elapsed_seconds']:.1f} s</text>"]
    return (f"<svg viewBox='0 0 900 {55+51*len(rows)}' role='img' aria-label='{escape(title)}'>"
            + "".join(elements) + "</svg>")


def comparison_rows(data):
    return [(r["case"], f"{r['elapsed_seconds']:.2f}",
             f"{r['elapsed_seconds']/data['steps']:.2f}",
             r["newton_iterations"], r["linear_solves"] or "—",
             r["linear_iterations"] or "—",
             fmt(r["max_true_linear_residual"]),
             fmt(r.get("max_field_scaled_diff_vs_native")),
             fmt(r.get("peak_process_rss_mib"), 4))
            for r in data["runs"] if r["passed"]]


def main():
    table2 = load("table_2step")
    table4 = load("table_4step_quiet")
    table4_verbose = load("table_4step_verbose")
    table1000 = load("table_jacobi1000")
    ideal10 = load("ideal_10step")
    ideal50 = load("ideal_50step")
    assert len(table2["runs"]) == 17 and len(ideal10["runs"]) == 18
    assert all(r["passed"] for d in (table4, ideal50) for r in d["runs"])
    assert table4["binary_sha256"] == table2["binary_sha256"]
    assert ideal50["binary_sha256"] == ideal10["binary_sha256"]
    table_screen = [(r["case"], "成功" if r["passed"] else "失敗",
                     r["completed_newton_calls"],
                     r["linear_iterations"] or "—",
                     fmt(r.get("last_reported_residual")),
                     r["failure"] or "—") for r in table2["runs"]]
    ideal_screen = [(r["case"], "成功" if r["passed"] else "失敗",
                     r["completed_newton_calls"],
                     r["linear_iterations"] or "—",
                     r["failure"] or (f"MG cap {r['mg_vcycle_limit_events']}回" if
                                       r["case"] == "mg_converged" else "—"))
                    for r in ideal10["runs"]]
    table_ext = [(r["case"], r["linear_iterations"],
                  fmt(r.get("last_reported_residual")), r["failure"])
                 for r in table1000["runs"]]
    headings = ["Solver / preconditioner", "Wall s", "s/step", "Newton反復",
                "線形solve", "線形反復", "最大真Schur残差", "最終場差 vs native", "最大RSS MiB"]
    html = f"""<!doctype html><html lang='ja'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>NR-FLD collapse solver・前処理比較</title><style>
body{{font:16px/1.65 system-ui,'Noto Sans JP',sans-serif;color:#193039;background:#f4f7f8;margin:0}}
main{{max-width:1150px;margin:auto;padding:30px 22px 70px}}h1{{font-size:2rem;line-height:1.3}}
h2{{border-bottom:2px solid #bfd0d5;padding-bottom:6px;margin-top:38px}}h3{{margin-top:27px}}
.box{{background:white;border:1px solid #d9e3e6;border-radius:12px;padding:20px;margin:17px 0}}
.note{{background:#fff8e8;border-left:5px solid #d49a3c;padding:12px 16px;margin:17px 0}}
.good{{background:#eef8f3;border-left:5px solid #2b947a;padding:12px 16px;margin:17px 0}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{white-space:nowrap;text-align:left;padding:7px 9px;border-bottom:1px solid #e1eaed}}
th{{background:#e8f0f3}}tr:nth-child(even){{background:#f7fafb}}svg{{width:100%;height:auto;font:14px system-ui}}
a{{color:#185b8c}}code{{background:#e7eef1;padding:2px 5px}}.small{{color:#56707a;font-size:.91rem}}
</style></head><body><main>
<h1>NR-FLD collapse：solverと前処理の実測比較</h1>
<p>WOR-199の隔離実験、2026-12-01。Lis 2.1.26 USER matrix-free、既存MG、内製FGMRESを同一物理入力・同一バイナリで比較した。2 MPI ranks、32³ root cells。</p>
<div class='note'>表EOSの非磁化adaptive collapseと、理想EOSの回転・磁化collapseは別問題。前者の早期2/4 step、後者の10/50 stepを混ぜて速度順位を付けない。いずれもfirst-core到達の長時間計算ではない。</div>
<h2>1. 表EOS・adaptive collapse</h2>
<p>Tomida EOS、Semenov opacity、自己重力。線形相対残差要求1e-6、Newton要求1e-5。4 stepの比較は詳細診断を両経路で無効にして計時した。</p>
<div class='box'>{chart(table4['runs'],'Table EOS four-step elapsed time')}</div>
{table(headings,comparison_rows(table4))}
<p>Lis FGMRES+MGはこの4 stepで内製FGMRES+MGの{table4['runs'][0]['elapsed_seconds']/table4['runs'][1]['elapsed_seconds']:.2f}倍短いwall timeだった。両者は15線形solve、747/759線形反復。最終場差は{table4['runs'][1]['max_field_scaled_diff_vs_native']:.2e}、最終物理時刻差は{table4['runs'][1]['final_time_abs_diff_vs_native']:.2e} code units。MGの前処理回数・処理内容と外側Newtonの収束は条件ごとに確認している。</p>
<p class='small'>詳細診断ありの4 step追試はnative {table4_verbose['runs'][0]['elapsed_seconds']:.1f} s、Lis {table4_verbose['runs'][1]['elapsed_seconds']:.1f} sで、両経路の反復数は同一。ログ量はnative約1.1 MB、Lis約28 KB。診断を切っても速度差は残った。計時は各条件1回のローカル実行。</p>
<h3>2 stepでの全候補スクリーニング</h3>
<p>Lisで許可される11種類のKrylov法をJacobi前処理で試し、noneはGMRES/FGMRES/BiCGSTABで試した。MG V-cycle前処理は可変性を考慮してLis FGMRESにのみ接続できる。下表の失敗行のwall timeは途中停止までの時間なので性能比較に使わない。</p>
{table(['経路','結果','Newton完了','線形反復','最後のLis報告残差','停止理由'],table_screen)}
<p>MG単独はNewtonの<code>backtracking_exhausted</code>。Lisのnone/Jacobi条件はすべて<code>LIS_MAXITER</code>。上限を1000に延ばした追試も失敗した。</p>
{table(['1000反復追試','線形反復計','最後のLis報告残差','停止理由'],table_ext)}
<h2>2. 理想EOS・回転磁化collapse</h2>
<p>同じ32³ root、2 ranksで50 step。線形相対残差要求1e-8、非線形要求1e-3のsmoke設定。すべて同一Lis対応バイナリで実行。</p>
<div class='box'>{chart(ideal50['runs'],'Ideal EOS fifty-step elapsed time')}</div>
{table(headings,comparison_rows(ideal50))}
<p>Lis BiCGSTAB+Jacobiは50 stepで完走し、この予備計時では最短だった。一方、線形反復は12,094回でMG付きFGMRESの約3倍。MG単独の既定設定は初回Newtonで失敗。MGに1e-8を要求し100 V-cycle上限とした10 step試験はNewtonが完走したが、MGは30回上限に達し、内製FGMRESとの最終場差は1.09e-7だった。線形精度を揃えた成功とは扱わない。</p>
<p>完走した全試験で最終HDF5場は有限で、密度・圧力・放射エネルギーは正だった。これは初期区間の基本検査であり、保存性・長時間の物理進化を検証したものではない。</p>
<h3>10 stepでの候補スクリーニング</h3>
{table(['経路','結果','Newton完了','線形反復','停止理由・注意'],ideal_screen)}
<h2>3. 判断と範囲</h2>
<div class='good'>表EOS・adaptive collapseのこの早期区間では、Lis FGMRES+既存MGだけが内製FGMRES+MGと同じ線形許容値で完走した。Jacobiやnoneは有効な代替前処理になっていない。理想EOS・回転磁化の早期50 stepではLis BiCGSTAB+Jacobiも有望な軽量候補として残る。</div>
<p>wall timeはMPI起動・初期化・出力を含む。最大RSSは<code>/usr/bin/time -v</code>の最大プロセス値で、rank合計ではない。各成功条件は単回計測で、CPU負荷の揺れ、より大きい格子、長時間collapse、restart・保存性、XD2000での再測定が必要。Lis内蔵ILU/AMGはUSER matrix-free実系では使用しておらず、CSR組立て費用を含む別設計になる。</p>
<p class='small'>元データ: <a href='../tst/nrfld_solver_poc/wor199_collapse_matrix_table_4step_quiet_20261201.csv'>表EOS 4 step</a>、<a href='../tst/nrfld_solver_poc/wor199_collapse_matrix_table_2step_20261201.csv'>表EOS全候補</a>、<a href='../tst/nrfld_solver_poc/wor199_collapse_matrix_ideal_50step_20261201.csv'>理想EOS 50 step</a>、<a href='../tst/nrfld_solver_poc/wor199_collapse_matrix_ideal_10step_20261201.csv'>理想EOS全候補</a>。JSONにはsource/binary/input/log SHAと計時条件を保存。</p>
</main></body></html>"""
    OUT.write_text(html)
    print(OUT)


if __name__ == "__main__":
    main()
