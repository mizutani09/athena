#!/usr/bin/env python3
"""Render the small Lis experiments as a standalone, dependency-free HTML file."""
from __future__ import annotations

import csv
import html
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "doc" / "nrfld_lis_experiment_summary.html"


def read(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def table(rows: list[dict[str, str]], columns: list[tuple[str, str]]) -> str:
    head = "".join(f"<th>{esc(label)}</th>" for _, label in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{esc(row.get(key, ''))}</td>" for key, _ in columns) + "</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def iteration_chart(rows: list[dict[str, str]]) -> str:
    # Totals are compared only within the same case; all cases have the same
    # number of Newton linear solves for each candidate shown.
    cases = ["diffusion_2blocks", "coupled_2blocks", "diffusion_8blocks"]
    labels = {"diffusion_2blocks": "Diffusion · 2 blocks",
              "coupled_2blocks": "Coupled · 2 blocks / 2 steps",
              "diffusion_8blocks": "Diffusion · 8 blocks"}
    colors = {"native_fgmres": "#173a63", "lis_fgmres": "#078282",
              "lis_bicgstab": "#de7a30"}
    max_total = max(sum(map(int, row["linear_iterations"].split(";"))) for row in rows)
    parts = ['<svg viewBox="0 0 860 680" role="img" aria-label="各ケースのKrylov反復総数">']
    parts.append('<line x1="290" y1="34" x2="290" y2="646" stroke="#b8c6d3"/>')
    for group, case in enumerate(cases):
        subset = [r for r in rows if r["case"] == case]
        y0 = 54 + group * 205
        parts.append(f'<text x="12" y="{y0}" class="chart-heading">{esc(labels[case])}</text>')
        for i, row in enumerate(subset):
            total = sum(map(int, row["linear_iterations"].split(";")))
            y = y0 + 23 + i * 36
            width = 470 * total / max_total
            solver = row["solver"].replace("native_", "Native ").replace("lis_", "Lis ")
            if row["preconditioner"] == "mg_vcycle":
                solver += " + MG"
            parts.append(f'<text x="12" y="{y+15}" class="chart-label">{esc(solver)}</text>')
            parts.append(f'<rect x="290" y="{y}" width="{width:.1f}" height="21" rx="4" fill="{colors[row["solver"]]}"/>')
            parts.append(f'<text x="{300+width:.1f}" y="{y+16}" class="chart-value">{total}</text>')
    parts.append('</svg>')
    return "".join(parts)


def restart_chart(rows: list[dict[str, str]]) -> str:
    parts = ['<svg viewBox="0 0 850 220" role="img" aria-label="再起動後の場の差と合格閾値">']
    for exponent in range(-16, -9):
        x = 175 + (exponent + 16) * 90
        parts.append(f'<line x1="{x}" y1="23" x2="{x}" y2="165" stroke="#ccd8df"/>')
        parts.append(f'<text x="{x}" y="188" text-anchor="middle" class="chart-label">10^{exponent}</text>')
    for index, row in enumerate(rows):
        value = float(row["max_field_scaled_restart_diff"])
        x = 175 + (math.log10(value) + 16) * 90
        y = 46 + index * 62
        parts.append(f'<text x="15" y="{y+16}" class="chart-label">{esc(row["solver"].upper())}</text>')
        parts.append(f'<rect x="175" y="{y}" width="{x-175:.1f}" height="24" rx="4" fill="{("#173a63", "#078282")[index]}"/>')
        parts.append(f'<text x="{x+8:.1f}" y="{y+17}" class="chart-value">{value:.2e}</text>')
    parts.append('<text x="715" y="20" text-anchor="middle" class="chart-label">合格閾値 1e-10</text></svg>')
    return "".join(parts)


def main() -> None:
    toy_serial = read("results_serial.csv")
    toy_mpi = read("results_mpi2.csv")
    edge_serial = read("results_edge_serial.csv")
    edge_mpi = read("results_edge_mpi2.csv")
    real_mpi = read("wor199_mpi_uniform_results.csv")
    real_serial = read("wor199_coupled_closed_box_results.csv")
    uniform_serial = read("wor199_uniform_diff_results.csv")
    restart = read("wor199_mpi_restart_results.csv")
    assert len(toy_serial) == len(toy_mpi) == 12
    assert len(edge_serial) == len(edge_mpi) == 13
    assert all(r["status"] == "PASS" for r in toy_serial + toy_mpi)
    assert all(r["pass"] == "PASS" for r in edge_serial + edge_mpi)
    assert all(r["result"] == "PASS" for r in real_mpi + real_serial)
    assert all(r["status"] == "PASS" for r in uniform_serial)
    assert len(restart) == 2 and all(r["result"] == "PASS" for r in restart)
    assert {r["lis_status"] for r in edge_mpi if r["case"] == "maxiter_one"} == {"4"}
    assert {r["api_status"] for r in edge_mpi if r["case"] == "maxiter_one"} == {"0"}
    assert {r["lis_status"] for r in edge_mpi if r["case"] == "singular_inconsistent"} == {"2"}
    toy = [dict(r, ranks=str(rank)) for rank, source in ((1, toy_serial), (2, toy_mpi)) for r in source]
    edges = [dict(r, ranks=str(rank)) for rank, source in ((1, edge_serial), (2, edge_mpi)) for r in source]
    toy_columns = [("ranks", "Ranks"), ("problem", "問題"), ("solver", "Solver"),
                   ("preconditioner", "前処理"), ("iterations", "反復"),
                   ("true_relative_residual", "真の相対残差"),
                   ("relative_solution_error", "相対解誤差"), ("status", "結果")]
    edge_columns = [("ranks", "Ranks"), ("case", "試験"), ("solver", "Solver"),
                    ("api_status", "API戻り値"), ("lis_status", "Solver status"),
                    ("iterations", "Lis反復表示"), ("true_residual", "真残差"),
                    ("expected", "期待"), ("pass", "結果")]
    mpi_columns = [("case", "問題"), ("solver", "Solver"),
                   ("preconditioner", "前処理"), ("linear_iterations", "線形反復列"),
                   ("max_true_relative_schur_residual", "最大真のSchur相対残差"),
                   ("final_newton_l2", "最終Newton L2"),
                   ("athena_rank0_cpu_seconds", "rank0 CPU秒"),
                   ("lis_peak_rank_rss_mib", "Lis rank最大RSS MiB"),
                   ("max_field_scaled_diff_vs_native", "Native比・場の最大scaled差"),
                   ("result", "結果")]
    serial_columns = [("solver", "Solver"), ("preconditioner", "前処理"),
                      ("linear_iterations_per_solve", "線形反復列"),
                      ("max_true_relative_residual", "最大真の相対残差"),
                      ("final_newton_l2", "最終Newton L2"),
                      ("wall_seconds", "wall秒"), ("peak_rss_kib", "peak RSS KiB"),
                      ("result", "結果")]
    uniform_columns = [("solver", "Solver"), ("preconditioner", "前処理"),
                       ("newton_iterations", "Newton反復"),
                       ("linear_iterations_by_newton", "線形反復列"),
                       ("max_true_relative_schur_residual", "最大真のSchur相対残差"),
                       ("final_newton_l2", "最終Newton L2"),
                       ("athena_cpu_seconds", "Athena CPU秒"),
                       ("process_peak_rss_mib", "peak RSS MiB"),
                       ("status", "結果")]
    restart_columns = [("solver", "Solver"), ("direct_newton_solves", "連続Newton"),
                       ("segment_newton_solves", "前半Newton"),
                       ("restarted_newton_solves", "再起動後Newton"),
                       ("time_difference_ulps", "時刻差 ULP"),
                       ("max_field_scaled_restart_diff", "連続/再起動・最大場差"),
                       ("final_mass_relative_drift", "質量相対変化"),
                       ("final_energy_relative_drift", "エネルギー相対変化"),
                       ("lis_vs_native_direct_field_scaled_diff", "Lis/Native連続場差"),
                       ("result", "結果")]
    chart = iteration_chart(real_mpi)
    restart_figure = restart_chart(restart)
    page = f'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NR-FLD × Lis — 試作と検証のまとめ</title>
<style>
:root {{ color-scheme: light; --ink:#142b3b; --muted:#526775; --line:#ccd8df; --soft:#f3f7f8; --teal:#078282; }}
* {{ box-sizing:border-box }} body {{ margin:0; font:16px/1.65 system-ui,-apple-system,"Noto Sans JP",sans-serif; color:var(--ink); background:#eef3f5 }}
main {{ max-width:1160px; margin:auto; padding:24px }} header {{ background:linear-gradient(125deg,#12334e,#086e74); color:white; padding:38px 42px; border-radius:16px }}
h1 {{ font-size:clamp(26px,4vw,40px); margin:0 0 8px }} h2 {{ font-size:24px; margin:0 0 16px }} h3 {{ font-size:18px; margin:22px 0 10px }}
p {{ margin:8px 0 14px }} a {{ color:#08677a }} header a {{ color:#d8fffa }}
section {{ background:white; margin:18px 0; padding:28px 32px; border:1px solid #dce6ea; border-radius:14px; box-shadow:0 4px 16px #102d3d0b }}
.lede {{ font-size:18px; max-width:820px }} .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin:20px 0 0 }}
.card {{ background:#ffffff18; border:1px solid #ffffff55; border-radius:10px; padding:14px }} .card strong {{ display:block; font-size:25px }}
.callout {{ border-left:5px solid var(--teal); background:#eef8f7; padding:14px 18px; border-radius:6px }}
.pending {{ border-left-color:#cc8236; background:#fff5e7 }}
.scroll {{ overflow-x:auto; max-height:510px; border:1px solid var(--line); border-radius:8px }}
table {{ border-collapse:collapse; width:100%; font-size:13px; white-space:nowrap }} th,td {{ padding:8px 10px; border-bottom:1px solid #e1e9ec; text-align:left }}
th {{ background:#edf4f6; position:sticky; top:0; z-index:1 }} tr:nth-child(even) {{ background:#fafcfc }}
.figure {{ background:var(--soft); border:1px solid var(--line); border-radius:10px; padding:18px; margin:18px 0 }} svg {{ width:100%; height:auto }}
.chart-heading {{ font-size:15px; font-weight:700; fill:#163b52 }} .chart-label {{ font-size:12px; fill:#314b5b }} .chart-value {{ font-size:13px; font-weight:700; fill:#163b52 }}
figcaption,.small {{ font-size:13px; color:var(--muted) }} code {{ background:#eaf0f2; padding:2px 4px; border-radius:4px }}
ol,ul {{ padding-left:24px }} li {{ margin:5px 0 }} footer {{ color:var(--muted); font-size:13px; padding:16px 3px 28px }}
@media(max-width:650px) {{ main {{ padding:10px }} header,section {{ padding:22px 18px }} }}
@media print {{ body {{ background:white }} main {{ max-width:none }} section {{ break-inside:avoid; box-shadow:none }} .scroll {{ max-height:none }} }}
</style></head><body><main>
<header><h1>NR-FLD × Lis<br>試作と検証のまとめ</h1>
<p class="lede">2026年11月30日現在。WOR-195/198の監査からWOR-196のtoy PoC、WOR-199の実Newton–Schur接続まで、動いた範囲と次の検証条件を整理した。</p>
<div class="cards"><div class="card"><strong>24 / 24</strong>toy A/B 成功</div><div class="card"><strong>26 / 26</strong>toy境界試験が期待通り</div><div class="card"><strong>2 ranks</strong>uniform実系MPI確認</div><div class="card"><strong>AMR保留</strong>Lis接続は未実装</div></div></header>
<section><h2>判断</h2><p><b>Lis 2.1.26をNR-FLD Newton–Schur用の任意選択Krylov backendとして採用する。</b> 初期導入はuniform gridに限定する。既定のMG・FGMRES・uniform PCGは維持し、汎用solver libraryや常時CSR組立は追加しない。</p>
<div class="figure"><svg viewBox="0 0 980 230" role="img" aria-label="NR-FLD SchurとLisの責務分担">
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10Z" fill="#587486"/></marker></defs>
<rect x="18" y="30" width="190" height="74" rx="10" fill="#173a63"/><text x="113" y="59" text-anchor="middle" fill="white" font-size="16">Newton–Schur</text><text x="113" y="82" text-anchor="middle" fill="white" font-size="13">係数・RHS</text>
<rect x="260" y="30" width="196" height="74" rx="10" fill="#077c7c"/><text x="358" y="59" text-anchor="middle" fill="white" font-size="16">Athena++ adapter</text><text x="358" y="82" text-anchor="middle" fill="white" font-size="13">owned cells / 真残差</text>
<rect x="510" y="30" width="194" height="74" rx="10" fill="#077c7c"/><text x="607" y="59" text-anchor="middle" fill="white" font-size="16">Lis USER</text><text x="607" y="82" text-anchor="middle" fill="white" font-size="13">Krylov 反復</text>
<rect x="758" y="30" width="200" height="74" rx="10" fill="#173a63"/><text x="858" y="59" text-anchor="middle" fill="white" font-size="16">Newton に返す</text><text x="858" y="82" text-anchor="middle" fill="white" font-size="13">収束を独立確認</text>
<path d="M208 67H253M456 67H503M704 67H751" stroke="#587486" stroke-width="3" marker-end="url(#arrow)"/>
<rect x="345" y="144" width="276" height="64" rx="10" fill="#e7f4f2" stroke="#078282"/><text x="483" y="171" text-anchor="middle" fill="#123b45" font-size="15">既存の境界通信・MG V-cycle</text><text x="483" y="191" text-anchor="middle" fill="#123b45" font-size="12">Matvec と前処理から呼ぶ</text>
<path d="M607 105V129H483V138" fill="none" stroke="#587486" stroke-width="2" marker-end="url(#arrow)"/>
</svg><figcaption>図1. 演算子と分散配置はAthena++が所有する。Lisへの橋はSchur系に限定する。</figcaption></div>
<p>根拠：<a href="https://www.ssisc.org/lis/lis-ug-en.pdf">Lis User Guide</a> のUSER行列、<a href="https://github.com/anishida/lis/tree/2.1.26">Lis 2.1.26 source</a> のMPI所有権API、<a href="https://petsc.org/main/manual/mat/">matrix-free shell設計</a>、<a href="https://petsc.org/release/manualpages/KSP/KSPFGMRES/">可変前処理とFGMRES</a>。MG V-cycleはLis FGMRESとの組み合わせに限定した。</p></section>
<section><h2>1. toy PoC：既知解を持つ7点stencil</h2><p>SPD拡散と非対称diffusion＋driftを12³格子で解いた。1/2 ranks、GMRES・FGMRES・BiCGSTAB、none/Jacobiの全24条件で既知解誤差と独立真残差を確認した。</p>
{table(toy,toy_columns)}<p class="small">真の相対残差は独立計算。時間はミリ秒級の単発測定のため、速度順位には使わない。</p></section>
<section><h2>2. 終了理由と初期値</h2><p>ゼロ右辺、非ゼロ初期値、厳密解の初期値、強制反復上限を各solverで1/2 ranksに適用した。厳密解を初期値にした場合はLis表示1反復で残差0。BiCGSTABには矛盾したゼロ作用素も与え、<code>LIS_BREAKDOWN = 2</code> と真残差1を確認した。</p>
<div class="callout"><b>確認できた落とし穴：</b>上限到達時は <code>lis_solve</code> が0を返しても、solver statusは <code>LIS_MAXITER = 4</code> で真残差は約0.66〜0.71。breakdownでもAPI戻り値は0。API戻り値だけでNewtonへ解を渡してはいけない。</div>
{table(edges,edge_columns)}</section>
<section><h2>3. 実際のNR-FLD Schur系：uniform MPI 2 ranks</h2><p>diffusion（2/8 MeshBlock）とcoupled closed box（2 MeshBlock・2 step）を、既存FGMRES＋MGと同じ入力で比較した。全ケースでNewton収束。Lis FGMRES＋MGは既存法と線形反復列が一致した。</p>
<figure class="figure">{chart}<figcaption>図2. ケース内で合計した線形Krylov反復数。各ケースで線形solve回数は同じ。solver間の処理時間・MPI通信量の比較を意味しない。</figcaption></figure>
{table(real_mpi,mpi_columns)}
<p>diffusionのx/y/z単精度sliceはnativeとbitwise一致。coupledのfull-domain倍精度場はfield-scaled差が最大3.9×10⁻¹⁵。最大の独立真Schur相対残差は約8.90×10⁻⁹。Lisなしの通常MPIビルドと既定MGも通過した。</p>
<p class="small">rank0 CPU秒とLis rank最大RSSは小規模単発実行の観測値。native RSSは未取得。速度・メモリ優位の結論は出していない。</p></section>
<section><h2>4. serial実系比較</h2><h3>Uniform diffusion · 16³ / 1 step</h3><p>native MGとFGMRES、Lisの複数solver・前処理を同じ実Schur系で比較。MG単独は線形反復と真残差の診断値が未記録のためNAとした。</p>{table(uniform_serial,uniform_columns)}
<h3>Coupled closed box · 8³ / 2 steps</h3><p>native MG、native FGMRES、Lis各法の実Newton系比較。全条件で収束した。</p>{table(real_serial,serial_columns)}</section>
<section><h2>5. uniform MPI restart・保存量</h2><p>2 ranks・2 MeshBlockの結合closed boxで、連続2ステップと1ステップ後のcheckpointから再起動した経路を比較した。NativeとLisはともに最終時刻がbitwise一致し、質量・エネルギーの連続/再起動差は0。</p>
<figure class="figure">{restart_figure}<figcaption>図3. 最終場の連続実行と再起動の差。変数ごとに max(1, その変数の最大絶対値) で規格化。ほぼゼロの横速度の差も残る尺度で比較した。</figcaption></figure>
{table(restart,restart_columns)}<p class="small">Lisの最大差1.23e-11とLis/Native連続場差3.71e-11は、ほぼゼロのvel2/vel3で生じた。各Newton solveは収束。詳細と実行手順は<a href="nrfld_lis_mpi_restart_gate.md">restart gate記録</a>。</p></section>
<section><h2>6. AMRと残作業</h2><div class="callout pending"><b>Lis AMRは未実装・未検証。</b>既存FGMRESのstatic AMR Test Cを2 ranksで実行し、線形性診断は加法性2.88×10⁻¹⁶、斉次性6.10×10⁻¹⁶で通過した。この1ケースの結果をLis AMR対応の証拠には使わない。</div>
<ol><li>AMR/SMR：level別owned-vector配置、粗細境界の補正ghost、global真残差、セルを持たないrank、動的regridを確認する。</li>
<li>実系回帰：今回のuniform MPI短時間restartと閉箱の質量・エネルギーは通過。次に長めの物理検証を既存経路と比較する。</li>
<li>堅牢性：toyでは矛盾したゼロ作用素のbreakdownを確認した。他のbreakdown、数値非有限、実系の失敗時MPI同期を追加評価する。</li>
<li>性能：同一解精度で複数回のwall・MPI通信・rank最大RSSを採り、Lis setupを含めて比較する。大規模HPCはまだ実施しない。</li></ol></section>
<section><h2>証跡と論文用ソース</h2><ul>
<li><a href="https://github.com/mizutani09/athena/pull/5">Draft PR #5</a> toy PoC、<a href="https://github.com/mizutani09/athena/pull/6">#6</a> serial実Schur、<a href="https://github.com/mizutani09/athena/pull/7">#7</a> uniform MPI。PR #7は #6 の上に積んだ独立実験。</li>
<li>Lis MPI実行ファイルSHA256：<code>1adffa8a2aac28f9945e9938b5ada860b69217134c57f28a1e39308fd4d33ea4</code>。ビルドと入力は<a href="nrfld_lis_adoption_mpi_amr_gate.md">設計資料</a>を参照。</li>
<li>WOR-114論文用integration候補の確認時head：<code>6496242d9</code>。worktreeはclean。Linear上はIn Progressで、正式な固定タグは未確認。今回そのソースと計算成果物は変更していない。</li>
</ul></section>
<footer>Generated from committed CSV files by <code>tst/nrfld_solver_poc/render_lis_summary.py</code>. This report is a record of small experiments, not a production performance claim.</footer>
</main></body></html>'''
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT} ({len(page):,} bytes)")


if __name__ == "__main__":
    main()
