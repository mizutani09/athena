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


def expanded_solver_chart(coupled: list[dict[str, str]],
                          diffusion: list[dict[str, str]]) -> str:
    def representative(rows: list[dict[str, str]]) -> dict[str, float]:
        selected = [r for r in rows if r["preconditioner"] == "none"
                    or (r["method"] == "fgmres" and r["preconditioner"] == "mg_vcycle")]
        return {r["method"] + ("+MG" if r["preconditioner"] == "mg_vcycle" else ""):
                sum(map(int, r["linear_iterations"].split(";")))
                / len(r["linear_iterations"].split(";")) for r in selected}
    a, b = representative(coupled), representative(diffusion)
    keys = list(a)
    parts = ['<svg viewBox="0 0 850 660" role="img" aria-label="追加solverの平均反復数">']
    parts.append('<text x="180" y="20" class="chart-label">■ 結合closed box</text>')
    parts.append('<text x="380" y="20" class="chart-label">■ 拡散</text>')
    for i, key in enumerate(keys):
        y = 42 + i * 49
        parts.append(f'<text x="12" y="{y+19}" class="chart-label">{esc(key)}</text>')
        for j, (values, color) in enumerate(((a, "#173a63"), (b, "#078282"))):
            value = values[key]
            width = value * 43
            yy = y + j * 20
            parts.append(f'<rect x="180" y="{yy}" width="{width:.1f}" height="16" rx="3" fill="{color}"/>')
            parts.append(f'<text x="{188+width:.1f}" y="{yy+13}" class="chart-value">{value:.1f}</text>')
    parts.append('</svg>')
    return "".join(parts)


def verification_iteration_chart(rows: list[dict[str, str]]) -> str:
    cases = ("diff", "marshak", "shock", "amr_c3")
    colors = {"native_fgmres": "#173a63", "lis_fgmres": "#078282",
              "lis_bicgstab": "#de7a30", "lis_orthomin": "#9a65a8"}
    values = {case: [r for r in rows if r["case"] == case] for case in cases}
    ratios = [int(r["inner_iterations_sum"]) / max(1, int(r["linear_solves"]))
              for case in cases for r in values[case]]
    ceiling = max(ratios)
    parts = ['<svg viewBox="0 0 860 720" role="img" aria-label="検証問題ごとの線形solveあたり平均反復数">']
    for group, case in enumerate(cases):
        y0 = 34 + group*168
        parts.append(f'<text x="12" y="{y0}" class="chart-heading">{esc(case)}</text>')
        for i, row in enumerate(values[case]):
            average = int(row["inner_iterations_sum"]) / max(1, int(row["linear_solves"]))
            y = y0 + 12 + i*31
            width = average / ceiling * 460
            parts.append(f'<text x="12" y="{y+18}" class="chart-label">{esc(row["solver"])}</text>')
            parts.append(f'<rect x="180" y="{y}" width="{width:.1f}" height="20" rx="3" fill="{colors[row["solver"]]}"/>')
            parts.append(f'<text x="{188+width:.1f}" y="{y+16}" class="chart-value">{average:.2f}</text>')
    parts.append('</svg>')
    return "".join(parts)


def cuboid_iteration_chart(rows: list[dict[str, str]]) -> str:
    selected = [r for r in rows if r["preconditioner"] == "none"
                or (r["method"] == "fgmres" and r["preconditioner"] == "mg_vcycle")]
    ceiling = max(sum(map(int, r["linear_iterations"].split(";"))) for r in selected)
    parts = ['<svg viewBox="0 0 860 540" role="img" aria-label="適応AMR立方体問題のKrylov総反復数">']
    for i, row in enumerate(selected):
        total = sum(map(int, row["linear_iterations"].split(";")))
        label = row["method"] + ("+MG" if row["preconditioner"] == "mg_vcycle" else "")
        y = 18 + 43*i
        width = 450 * total / ceiling
        color = "#b6554f" if row["result"] == "FAIL" else ("#078282" if row["preconditioner"] == "mg_vcycle" else "#173a63")
        parts.append(f'<text x="12" y="{y+17}" class="chart-label">{esc(label)}</text>')
        parts.append(f'<rect x="180" y="{y}" width="{width:.1f}" height="22" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{190+width:.1f}" y="{y+17}" class="chart-value">{total}{" / 途中停止" if row["result"] == "FAIL" else ""}</text>')
    parts.append('</svg>')
    return "".join(parts)


def preconditioner_scale_chart(rows: list[dict[str, str]]) -> str:
    parts = ['<svg viewBox="0 0 900 420" role="img" aria-label="8倍サイズの前処理別反復数とwall中央値">']
    parts.append('<text x="290" y="22" class="chart-heading">総反復数</text>')
    parts.append('<text x="660" y="22" class="chart-heading">rank最大wall中央値・秒</text>')
    for i, row in enumerate(rows):
        y = 42 + i*39
        label = row["method"].replace("native_fgmres_mg", "Native MG 2+2")
        label = label.replace("fgmres_", "FGMRES ").replace("bicgstab_", "BiCGSTAB ")
        label = label.replace("mg_rb_", "MG RB ").replace("mg_plain_", "MG Jacobi ")
        label = label.replace("mg_double_", "MG double ")
        label = label.replace("2vc", "2 V-cycle")
        iterations = float(row["median_linear_iterations_total"])
        wall = float(row["median_rank_max_wall_seconds"])
        color = "#078282" if "mg_" in row["method"] else "#173a63"
        parts.append(f'<text x="10" y="{y+15}" class="chart-label">{esc(label)}</text>')
        parts.append(f'<rect x="250" y="{y}" width="{iterations/210*190:.1f}" height="20" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{255+iterations/210*190:.1f}" y="{y+15}" class="chart-value">{iterations:.0f}</text>')
        parts.append(f'<rect x="610" y="{y}" width="{wall/10*190:.1f}" height="20" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{615+wall/10*190:.1f}" y="{y+15}" class="chart-value">{wall:.2f}</text>')
    parts.append('</svg>')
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
    survey = read("results_solver_survey.csv")
    coupled_survey = read("wor199_real_solver_survey.csv")
    diffusion_survey = read("wor199_diff_solver_survey.csv")
    failure = read("wor199_mpi_failure_results.csv")
    repeat = read("wor199_repeat_benchmark_summary.csv")
    verification = read("wor199_verification_matrix.csv")
    physical = read("wor199_verification_physics.csv")
    static_amr = read("wor197_static_amr_gate.csv")
    dynamic_amr = read("wor197_dynamic_amr_gate.csv")
    followup_amr = read("wor197_followup_amr.csv")
    xd_amr = read("wor197_xd_amr.csv")
    shock_repeats = read("wor199_shock_timing_repeats.csv")
    cuboid_survey = read("wor197_cuboid_solver_survey.csv")
    cuboid_repeat = read("wor197_cuboid_repeat_summary.csv")
    xd_cuboid_survey = read("wor197_xd_cuboid_solver_survey.csv")
    large_local = read("wor197_large_preconditioner_local4.csv")
    large_2vc_local = read("wor197_large_preconditioner_2vc_local4.csv")
    large_xd = read("wor197_large_preconditioner_xd8.csv")
    large_repeat = read("wor197_large_pc_repeat_summary.csv")
    large_repeat_runs = read("wor197_large_pc_repeat_runs.csv")
    toy_pc_user24 = read("wor196_preconditioner_toy24.csv")
    toy_pc_user32 = read("wor196_preconditioner_toy32.csv")
    toy_pc_csr24 = read("wor196_preconditioner_csr_toy24.csv")
    toy_pc_csr32 = read("wor196_preconditioner_csr_toy32.csv")
    toy_pc_csr32_mpi2 = read("wor196_preconditioner_csr_toy32_mpi2.csv")
    toy_pc_saamg24 = read("wor196_preconditioner_saamg_active24_mpi2.csv")
    toy_pc_saamg32 = read("wor196_preconditioner_saamg_active32_mpi2.csv")
    assert len(toy_serial) == len(toy_mpi) == 12
    assert len(edge_serial) == len(edge_mpi) == 13
    assert all(r["status"] == "PASS" for r in toy_serial + toy_mpi)
    assert all(r["pass"] == "PASS" for r in edge_serial + edge_mpi)
    assert all(r["result"] == "PASS" for r in real_mpi + real_serial)
    assert all(r["status"] == "PASS" for r in uniform_serial)
    assert len(restart) == 2 and all(r["result"] == "PASS" for r in restart)
    assert len(survey) == 72 and sum(r["status"] == "PASS" for r in survey) == 62
    assert len(coupled_survey) == len(diffusion_survey) == 23
    assert all(r["result"] == "PASS" for r in coupled_survey + diffusion_survey)
    assert len(failure) == 8 and all(r["result"] == "PASS" for r in failure)
    assert len(repeat) == 16 and all(r["pass_count"] == "5" for r in repeat)
    assert len(verification) == 20 and all(r["result"] == "PASS" for r in verification)
    assert len(physical) == 5 and all(r["result"] == "PASS" for r in physical)
    assert len(static_amr) == 5 and all(r["result"] == "PASS" for r in static_amr)
    assert len(dynamic_amr) == 4 and all(r["result"] == "PASS" for r in dynamic_amr)
    assert len(followup_amr) == 7 and sum(r["result"] == "PASS" for r in followup_amr) == 6
    assert sum(r["result"] == "EXPECTED_REJECTION" for r in followup_amr) == 1
    assert len(xd_amr) == 14 and all(r["result"] == "PASS" for r in xd_amr)
    assert len(shock_repeats) == 4 and all(r["result"] == "PASS" for r in shock_repeats)
    assert len(cuboid_survey) == 23 and sum(r["result"] == "PASS" for r in cuboid_survey) == 20
    assert len(cuboid_repeat) == 9 and all(r["pass_count"] == "3" for r in cuboid_repeat)
    assert len(xd_cuboid_survey) == 23 and sum(r["result"] == "PASS" for r in xd_cuboid_survey) == 20
    assert len(large_local) == 12 and sum(r["result"] == "PASS" for r in large_local) == 10
    assert len(large_2vc_local) == 1 and large_2vc_local[0]["result"] == "PASS"
    assert len(large_xd) == 11 and sum(r["result"] == "PASS" for r in large_xd) == 9
    assert len(large_repeat) == 9 and all(r["pass_count"] == "3" for r in large_repeat)
    assert len(large_repeat_runs) == 27 and all(r["result"] == "PASS" for r in large_repeat_runs)
    assert all(len(x) == 32 for x in (toy_pc_user24,toy_pc_user32,toy_pc_csr24,toy_pc_csr32,toy_pc_csr32_mpi2))
    assert len(toy_pc_saamg24) == len(toy_pc_saamg32) == 4
    assert all(r["status"] == "PASS" and r["preconditioner_active"] == "True" for r in toy_pc_saamg24+toy_pc_saamg32)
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
    toy_survey_columns = [("ranks", "Ranks"), ("problem", "問題"),
                          ("solver", "Solver"), ("preconditioner", "前処理"),
                          ("status", "結果"), ("iterations", "反復"),
                          ("true_relative_residual", "真の相対残差"),
                          ("relative_solution_error", "解の相対誤差")]
    real_survey_columns = [("method", "Solver"), ("preconditioner", "前処理"),
                           ("result", "結果"), ("linear_iterations", "反復列"),
                           ("max_true_relative_schur_residual", "最大真の相対残差"),
                           ("final_newton_l2", "最終Newton L2"),
                           ("field_scaled_diff_vs_native", "Native比・場差"),
                           ("lis_solve_seconds_sum", "Lis solve秒計"),
                           ("peak_rank_rss_mib", "rank最大RSS MiB")]
    failure_columns = [("case", "失敗条件"), ("exit_code", "終了コード"),
                       ("expected_marker", "診断"), ("timed_out", "timeout"),
                       ("completed_cycle", "cycle完了"), ("result", "結果")]
    repeat_columns = [("case", "問題"), ("method", "方法"),
                      ("pass_count", "成功/5"),
                      ("median_rank_max_wall_seconds", "rank最大wall中央値・秒"),
                      ("median_rank_max_cpu_seconds", "rank最大CPU中央値・秒"),
                      ("median_rank_max_rss_mib", "rank最大RSS中央値・MiB"),
                      ("median_lis_solve_seconds_sum", "Lis solve計中央値・秒")]
    verification_columns = [("case", "問題"), ("solver", "Solver"),
                            ("preconditioner", "前処理"), ("cycles", "サイクル"),
                            ("linear_solves", "線形solve"),
                            ("inner_iterations_sum", "総反復"),
                            ("max_relative_residual", "最大相対残差"),
                            ("residual_kind", "残差の種類"),
                            ("field_scaled_diff_vs_native", "Native比・場差"),
                            ("rank_max_wall_seconds", "rank最大wall秒"),
                            ("rank_max_rss_mib", "rank最大RSS MiB"),
                            ("result", "結果")]
    physical_columns = [("case", "問題"), ("physical_check", "物理量の確認"),
                        ("value", "測定値"), ("acceptance_limit", "判定上限"),
                        ("result", "結果")]
    amr_columns = [("comparison", "比較"), ("blocks", "Blocks"),
                   ("levels", "Level"), ("same_time", "時刻一致"),
                   ("same_topology", "配置一致"),
                   ("max_field_scaled_diff", "最大場差"), ("result", "結果")]
    dynamic_amr_columns = [("solver", "Solver"), ("ranks", "Ranks"),
                           ("steps", "ステップ"), ("initial_blocks", "初期blocks"),
                           ("initial_levels", "初期levels"),
                           ("final_blocks", "終了blocks"),
                           ("final_levels", "終了levels"),
                           ("linear_solves", "線形solve"),
                           ("inner_iterations_sum", "総反復"),
                           ("max_relative_residual", "最大相対残差"),
                           ("residual_kind", "残差の種類"),
                           ("field_scaled_diff_vs_native", "Native比・場差"),
                           ("direct_restart_field_diff", "連続/再起動・場差"),
                           ("result", "結果")]
    followup_amr_columns = [("case", "経路"), ("solver", "Solver"),
                            ("ranks", "Ranks"), ("linear_solves", "線形solve"),
                            ("inner_iterations_sum", "総反復"),
                            ("max_relative_residual", "最大相対残差"),
                            ("residual_kind", "残差の種類"),
                            ("final_blocks", "終了blocks"),
                            ("field_scaled_diff_vs_native", "Native比・場差"),
                            ("field_scaled_diff_vs_2rank", "2rank比・場差"),
                            ("lis_solve_seconds_sum", "Lis solve秒計"),
                            ("lis_peak_rank_rss_mib", "Lis rank最大RSS MiB"),
                            ("failure_reason", "停止理由"), ("result", "結果")]
    xd_amr_columns = [("case", "XD試験"), ("solver", "Solver"),
                      ("ranks", "Ranks"), ("nodes", "Nodes"),
                      ("cycles", "ステップ"),
                      ("initial_blocks", "初期blocks"), ("final_blocks", "終了blocks"),
                      ("linear_solves", "線形solve"),
                      ("inner_iterations_sum", "総反復"),
                      ("max_relative_residual", "最大相対残差"),
                      ("residual_kind", "残差の種類"),
                      ("field_scaled_diff_vs_native", "Native比・場差"),
                      ("field_scaled_diff_vs_1node", "1node比・場差"),
                      ("field_scaled_diff_vs_local4", "local 4rank比・場差"),
                      ("lis_solve_seconds_sum", "Lis solve秒計"),
                      ("lis_peak_rank_rss_mib", "Lis rank最大RSS MiB"),
                      ("result", "結果")]
    shock_repeat_columns = [("repeat", "反復"), ("backend", "Backend"),
                            ("cycles", "サイクル"),
                            ("rank_max_wall_seconds", "rank最大wall秒"),
                            ("rank_max_cpu_seconds", "rank最大CPU秒"),
                            ("rank_max_rss_mib", "rank最大RSS MiB"),
                            ("field_scaled_diff_vs_reference", "参照場との差"),
                            ("result", "結果")]
    cuboid_columns = [("method", "Solver"), ("preconditioner", "前処理"),
                      ("result", "結果"), ("reason", "理由"),
                      ("linear_iterations", "6 solve反復列／停止まで"),
                      ("max_true_relative_schur_residual", "最大真Schur相対残差"),
                      ("field_scaled_diff_vs_native", "Native比・場差"),
                      ("lis_solve_seconds_sum", "Lis solve秒計"),
                      ("peak_rank_rss_mib", "Lis rank最大RSS MiB")]
    cuboid_repeat_columns = [("method", "方法"), ("pass_count", "成功/3"),
                             ("median_rank_max_wall_seconds", "rank最大wall中央値・秒"),
                             ("range_rank_max_wall_seconds", "wall範囲・秒"),
                             ("median_rank_max_rss_mib", "rank最大RSS中央値・MiB"),
                             ("median_lis_linear_iterations_total", "Lis総反復中央値"),
                             ("median_lis_solve_seconds_sum", "Lis solve秒計中央値")]
    xd_cuboid_columns = [("method", "Solver"), ("preconditioner", "前処理"),
                         ("result", "結果"), ("reason", "理由"),
                         ("linear_iterations", "6 solve反復列／停止まで"),
                         ("max_true_relative_schur_residual", "最大真Schur相対残差"),
                         ("field_scaled_diff_vs_native", "Native比・場差")]
    large_repeat_columns = [("method", "方法・前処理"), ("pass_count", "成功/3"),
                            ("median_linear_iterations_total", "6 solve総反復"),
                            ("median_lis_solve_seconds_sum", "Lis solve秒計中央値"),
                            ("median_rank_max_wall_seconds", "rank最大wall中央値・秒"),
                            ("range_rank_max_wall_seconds", "wall範囲・秒"),
                            ("median_rank_max_rss_mib", "rank最大RSS中央値・MiB"),
                            ("median_max_true_relative_schur_residual", "最大真Schur残差中央値"),
                            ("median_field_scaled_diff_vs_native", "Native比・場差中央値")]
    toy_pc_columns = [("n", "格子辺"), ("matrix_format", "行列"),
                      ("ranks", "Ranks"), ("problem", "問題"),
                      ("solver", "Solver"), ("preconditioner", "前処理"),
                      ("preconditioner_active", "前処理実働"),
                      ("status", "結果"), ("iterations", "反復"),
                      ("true_relative_residual", "真相対残差"),
                      ("relative_solution_error", "既知解誤差"),
                      ("matrix_setup_seconds", "CSR構築秒"),
                      ("seconds_max", "Lis solve秒"),
                      ("peak_rss_mib_max", "rank最大RSS MiB")]
    large_failure_columns = [("method", "方法・前処理"), ("result", "結果"),
                             ("reason", "理由"), ("linear_iterations", "反復列"),
                             ("rank_max_wall_seconds", "rank最大wall秒")]
    chart = iteration_chart(real_mpi)
    restart_figure = restart_chart(restart)
    expanded_chart = expanded_solver_chart(coupled_survey, diffusion_survey)
    verification_chart = verification_iteration_chart(verification)
    cuboid_chart = cuboid_iteration_chart(cuboid_survey)
    preconditioner_chart = preconditioner_scale_chart(large_repeat)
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
<p class="lede">2026年12月1日現在。WOR-195/198の監査からWOR-196のtoy PoC、WOR-199の実Newton–Schur接続まで、動いた範囲と次の検証条件を整理した。</p>
<div class="cards"><div class="card"><strong>11 methods</strong>実Schurで選択可能</div><div class="card"><strong>20 / 20</strong>4検証問題＋static AMRが収束</div><div class="card"><strong>62 / 72</strong>追加toy比較が収束</div><div class="card"><strong>8 / 8</strong>MPI失敗ゲートが期待通り</div><div class="card"><strong>4 / 4</strong>小規模adaptive AMRが通過</div><div class="card"><strong>27 / 27</strong>8倍サイズの前処理再計測</div></div></header>
<section><h2>判断</h2><p><b>Lis 2.1.26をNR-FLD Newton–Schur用の任意選択Krylov backendとして採用する。</b> 通常はuniform gridを対象とし、static AMRとadaptive AMRは既定OFFの別々の実験フラグでだけ試す。既定のMG・FGMRES・uniform PCGは維持し、汎用solver libraryや常時CSR組立は追加しない。</p>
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
<section><h2>6. 追加Lis solver：toyの成功と失敗</h2><p>Lis 2.1.26の実装にあるCGS、BiCGSTAB(l)、GPBiCG、TFQMR、BiCGSafe、IDR(1)、IDR(s)、Orthominを追加した。CGとMINRESは対称正定値toyだけで試した。none/Jacobi、1/2 ranksの72条件中62条件が収束した。</p>
<div class="callout pending"><b>失敗例も保持：</b>CGSとTFQMRは非対称driftで1ランク反復上限、2ランクbreakdown。IDR(1)は同問題の2ランクでbreakdown。対称正定値toyのCG・MINRESは4/4ずつ通過したが、非対称Schurには公開していない。</div>
<details><summary>追加toy比較の全72行を開く</summary>{table(survey,toy_survey_columns)}</details><p class="small">各方法は別MPIプロセスで実行。非収束をPASSとして数えていない。</p></section>
<section><h2>7. 実Schur系の広域比較</h2><p>同じ11方法をnone/Jacobiで、さらにLis FGMRES＋MGを、結合closed boxとuniform diffusionで各23条件ずつ試した。両問題の計46条件はすべてNewtonまで収束。ただしtoyの失敗例がある方法を一般に安定と判定しない。</p>
<figure class="figure">{expanded_chart}<figcaption>図4. 各問題内での1線形solveあたり平均反復数。濃紺が結合closed box、青緑がdiffusion。問題の係数・solve回数が異なるため、棒の長さを速度比較には使わない。</figcaption></figure>
<h3>結合closed box · 2 blocks / 2 ranks / 2 steps</h3>{table(coupled_survey,real_survey_columns)}
<h3>Uniform diffusion · 8 blocks / 2 ranks / 1 step</h3>{table(diffusion_survey,real_survey_columns)}
<p class="small">MG V-cycleは可変前処理を許すLis FGMRESにだけ接続した。BiCGSTAB、BiCGSTAB(l)、BiCGSafe、Orthominはtoyと両実系で通過。IDR(s)も通過したが、今回の実系では反復数が多い。詳細は<a href="nrfld_lis_extended_solver_survey.md">追加solver調査</a>。</p></section>
<section><h2>7a. 適応AMR立方体：全11方法の比較</h2><p>中央立方体の細分化を粗視化する50→36ブロック、6 step、ローカル4 rankの同一Schur系で、11方法×none/JacobiとFGMRES+MGを調べた。23条件中20条件が真Schur相対残差1e-8以下で完走。TFQMR+noneは2 solve後、IDR(1)は両前処理で最初のsolve中にLis status 2（breakdown）となった。停止した条件の反復数は成功した6 solveの総数と比較できない。</p>
<figure class="figure">{cuboid_chart}<figcaption>図. 前処理なしの11方法とFGMRES+MG。赤は途中停止までの反復であり、収束時間を示さない。MG付きの37反復は最少だが、MGの1反復は高価。</figcaption></figure>
{table(cuboid_survey,cuboid_columns)}
<h3>同条件の繰り返し計測</h3><p>Nativeを含む代表9設定を4 rankで各3回、GNU timeで各rankのwallと最大RSSを取得した。27/27完走。Lis内部のsolve秒計とアプリ全体のrank最大wallを分けて示す。I/Oを含む全体wallはおおむね2.55〜3.43秒の範囲で、3回だけの差を本番性能の順位には使わない。</p>
{table(cuboid_repeat,cuboid_repeat_columns)}<p class="small">BiCGSTAB(l)、BiCGSafeなどの短い漸化式は、この問題ではMGなしでも76〜85反復で収束した。FGMRES+MGは37反復だがMGの費用によりLis solve秒計は前処理なしより長い。GMRES/FGMRESは基底保持・直交化の費用、BiCG系・TFQMR・IDR系はbreakdownと残差履歴、Orthominは問題によって反復増を観察する必要がある。Jacobiが必ず反復を減らすという結果ではなかった。</p></section>
<section><h2>7b. XD2000の2ノード再現</h2><p>P-test-aで同じ50→36ブロック・6 stepを2ノード・8 rankで23条件すべて実行した。20条件が真残差・Newton・場のゲートを通過。失敗したのはローカルと同じTFQMR+none、IDR(1)+none/Jacobiで、いずれもLis status 2。成功条件の多くは4 rankと線形反復総数が一致し、IDR(s)はnone 165→166、Jacobi 165→170とわずかに変化した。Lis FGMRES+MGは37反復、Nativeとの場差は0。</p>
{table(xd_cuboid_survey,xd_cuboid_columns)}<p class="small">XD実行は各条件1回で、アプリ全体の同条件wall/RSS比較は行っていない。局所実験の速度順位をXDへ外挿しない。実行job 352456は58秒で完了し、各方法の計算は35秒timeout以内。失敗3件はタイムアウトではなくbreakdown。</p></section>
<section><h2>7c. 前処理と問題サイズ：実Schurの8倍ケース</h2><p>前回の50→36ブロックを、同じ物理条件の400→288ブロック・64×48×48 root格子に拡大した。8³ MeshBlockでセル数は8倍。P-test-aの2ノード・8 rankで代表9設定を各3回測定し、27/27で6 Newton solve、独立真Schur相対残差1e-8以下、Nativeと時刻・AMR配置一致、場差1e-10以下となった。下の時間は同じGNU timeで測ったrank最大wallの中央値と範囲。</p>
<figure class="figure">{preconditioner_chart}<figcaption>図. 同一6 solveのKrylov総反復数（左）とアプリ全体のwall中央値（右）。軸は別々の尺度。MGを強めると反復は減るが、1反復と前処理構築の費用が増える。</figcaption></figure>
{table(large_repeat,large_repeat_columns)}
<p>MGの標準red-black 2+2は42反復・Lis solve計1.07秒。1+1は51反復・0.87秒、2 V-cycleは34反復・1.64秒だった。前処理なしFGMRESは189反復・0.53秒、Jacobiは210反復・0.62秒。BiCGSTAB noneは117反復・0.54秒。3+3 red-blackはローカル180秒、XD90秒でも最初のsolveを終えず、50ブロック・1 stepの30秒試験でもtimeout。初回の2 V-cycle試行は入力に設定キーがなく構成エラーになったため、キーを明示した入力で再試験し通過した。</p>
<p class="small">plain/double Jacobi smootherのXD単発実行は56/62秒だったが、3回の中央値は7.53/8.33秒で再現しなかった。単発外れ値を手法固有の性能として扱わない。Nativeに対応するLis内部タイマーはない。小規模の2ノード測定を本番性能に外挿しない。</p>
<details><summary>大きいケースの単発試験と停止理由を開く</summary><h3>ローカル4 rank</h3>{table(large_local,large_failure_columns)}<h3>XD 2ノード8 rank</h3>{table(large_xd,large_failure_columns)}<p>修正した2 V-cycleのローカル結果は6 solve/34反復で通過。詳細は専用CSVと<a href="nrfld_lis_preconditioner_scale_study.md">前処理・サイズ調査</a>。</p></details></section>
<section><h2>7d. Lis組み込み前処理：独立7点stencil PoC</h2><p>実Schur adapterはmatrix-free matvecと対角のみをLisに渡す。ILU/SSOR/AMGのための行アクセスやCSRは追加していない。別の既知解toyで24³/32³のSPD拡散・非対称diffusion+driftを解き、serial USER行callback、明示CSR、MPI 2 rank CSRを比較した。CSR構築秒とLis solve秒は別々に記録。前処理の実働状態も示す。</p>
<p>32³の非対称toyでは、前処理なしFGMRESの151反復に対し、serial USERのILU(k=0)は23、ILUTは18、Crout ILUは19、MFAMGは18反復。SSORはUSERでは利用不可だがCSRでは25反復で通過。CSR構築はこのtoyのserial単発で約0.015〜0.024秒で、CSRの最大RSSはidentity約37 MiBからILU系約43〜46 MiBへ増えた。これらは実Schurの測定値ではない。</p>
<p>既定のLisビルドにはSA-AMGが入っておらず、MPI 2 rank CSRで表示上成功しても前処理は実働していなかった。別に隔離した<code>USE_SAAMG=1</code>ビルドでは、非対称オプションを指定して32³のdiffusion+driftでFGMRESが151→8反復、BiCGSTABが4反復で通過。ただしrank最大RSSは約27→59 MiBに増えた。非対称オプションなしの最初の試験は1000反復上限まで非収束だった。</p>
<h3>32³・2 rank CSRの全方法</h3>{table(toy_pc_csr32_mpi2,toy_pc_columns)}
<details><summary>24³/32³のUSER・serial CSR・有効なSA-AMGの全結果を開く</summary>
{table(toy_pc_user24+toy_pc_user32+toy_pc_csr24+toy_pc_csr32+toy_pc_saamg24+toy_pc_saamg32,toy_pc_columns)}</details>
<p class="small">MPI toyのCSR構築秒はrank 0、Lis solve秒はrank最大値で、両者の和は参考値。Lis 2.1.26の<a href="https://www.ssisc.org/lis/lis-ug-en.pdf">公式User Guide</a>はMFAMGのUSER行列対応をserialに限定し、MPIではCSRを要求する。ILUなどのtoyでの少反復は、Newtonごとの係数更新・CSR再構築・AMR境界を含む実Schur性能の証拠ではない。判断理由とビルド条件は<a href="nrfld_lis_preconditioner_scale_study.md">前処理・サイズ調査</a>。</p></section>
<section><h2>8. MPI失敗経路と繰り返し計測</h2><p>反復上限、無効な方法名、LisなしビルドでのLis選択、rank 1だけの反復後・matvec境界交換前後・matvec出力NaN・MG V-cycle後の失敗を2ランクで検証。8/8件で非ゼロ終了し、計算サイクルを完了せずtimeoutもしなかった。後者5件はテスト用フラグで注入した。callback内で非有限値を検出した場合もMPI_Abortで全rankを停止する。</p>
{table(failure,failure_columns)}
<p>代表8設定を両問題で各5回、計80回実行して全て収束。下表はrank最大値の中央値。アプリ全体のwallにはMPI起動とI/Oが含まれ、Lisのsolve秒計には含まれない。小規模短時間のため速度順位を決める証拠とはしない。</p>
{table(repeat,repeat_columns)}<p class="small">rank最大RSSはnativeとLisを同じGNU timeで取得。全体wall中央値は約0.38〜0.45秒、Lisの線形solve計中央値は約0.001〜0.012秒で、前者は立ち上げ費用に強く支配される。通信中に生じる故障やプロセス消失は今回の注入試験の範囲外。</p></section>
<section><h2>9. 検証問題とAMR</h2><p>couple・diff・Marshak・shock tubeを2 ranksで、Native FGMRES+MG、Lis FGMRES+MG、Lis BiCGSTAB、Lis Orthominの4方法ずつ試した。さらにstatic AMR C3を10ステップで同じ4方法を比較し、20/20条件でNewtonまで収束。coupleの短い設定ではSchur RHSがゼロで、Krylov比較には使えない。</p>
<figure class="figure">{verification_chart}<figcaption>図5. 1線形solveあたりの平均反復数。問題ごとの難しさを比べる図ではない。MGありと前処理なしでは1反復の費用が異なる。</figcaption></figure>
{table(verification,verification_columns)}
<p>既存の物理参照を使った小格子の確認は5/5通過。shock tubeでは厳格Newton収束で時刻0.1まで進め、有限・正の熱力学量とNativeとの場の一致を確認した。高解像度の独立参照との誤差比較は今回行っていない。</p>{table(physical,physical_columns)}
<p><b>static AMRは実験フラグ <code>nrfld/lis_allow_static_amr=true</code> でのみ有効。</b>C1とC3の1ステップ、C3の10ステップ・5+5再起動で時刻・18ブロックのlevel 0/1配置・最終場を確認した。</p>{table(static_amr,amr_columns)}
<p><b>adaptive AMRは上記に加え <code>nrfld/lis_allow_adaptive_amr=true</code> が必要。</b>既定OFFのままならLisは非ゼロ終了する。両フラグを明示した小規模C3では、18個のlevel 0/1ブロックから4個のlevel 0ブロックへの再配置を含む6ステップを4方法で完走した。Lis FGMRES+MGはNativeと場がbitwise一致し、NativeとLisの直接実行/2ステップ後再起動もそれぞれbitwise一致した。</p>{table(dynamic_amr,dynamic_amr_columns)}
<p>追加の4 rank試験では、上のcoarsening経路が2 rankの最終場とbitwise一致した。粗い4ブロックのcheckpointからの再起動では4→18→4ブロックのrefinement/coarseningを実現し、NativeとLis FGMRES+MGがともに5つの線形solveを完了して最終場がbitwise一致した。実験用の既定OFF条件で中央立方体50→36ブロックの粗視化も通過。8 rankで4ブロックまで粗視化する試験はAthena++本体の負荷分散チェックが停止した。</p>{table(followup_amr,followup_amr_columns)}
<h3>XD2000：小規模3D・8 rank</h3><p>M-debugで32×16×16の3D Test Cを実行。横方向振幅0.02により、同じx位置でも初期放射場は横方向に最大0.0309変化する。static 72ブロックの4 stepと、adaptive 72→16ブロックの6 stepでNativeとLisを比較した。Intel MPIではC++ bindingを抑える <code>MPICH_SKIP_MPICXX</code> が必要だった。P-test-aの2ノード試験でもNative/Lis FGMRES+MGは6 stepを完了し、それぞれの1ノード最終場とbitwise一致。さらに中央の立方体を細分化した50ブロックの静的配置と、50→36ブロックの適応再配置も2ノードで通過した。後者ではLis FGMRES+MGの最終場がNativeとbitwise一致し、BiCGSTABとOrthominも収束。下表のLis solve時間とRSSはNativeと同一の測定器による比較ではない。</p>{table(xd_amr,xd_amr_columns)}
<div class="callout pending">adaptive AMRの成功は限定したrefinement条件とcoarse/fine配置についての結果。8 rankでセルを持たないrankのLis実行には到達していない。別の再細分化、SMR、本番性能、ハードウェア故障、MPI collective実行中のプロセス消失も未検証。両AMRフラグは本番ではOFFを保つ。</div>
<p>shock tubeの2回ずつの逐次計測を下に示す。先の混在負荷による単発wall値は速度順位に使わない。2回の短いローカル測定だけで本番性能は決めない。有限値チェックを加えた最終Lisビルドも1331サイクルを完走し、場差3.20e-15、rank最大wall 40.94秒、RSS 43.69 MiBだった。</p>{table(shock_repeats,shock_repeat_columns)}
<p class="small">再現条件と制限は<a href="nrfld_lis_verification_amr_gate.md">検証・AMRゲート記録</a>を参照。</p></section>
<section><h2>証跡と論文用ソース</h2><ul>
<li><a href="https://github.com/mizutani09/athena/pull/5">旧Draft PR #5</a> toy PoC、<a href="https://github.com/mizutani09/athena/pull/6">#6</a> serial実Schur、<a href="https://github.com/mizutani09/athena/pull/7">#7</a> uniform MPI。著者の希望に従い3件を未マージで閉じ、実験ブランチは保持。関連作業がまとまるまで新しいPRは作らない。</li>
<li>Lis MPI実行ファイルSHA256：<code>1adffa8a2aac28f9945e9938b5ada860b69217134c57f28a1e39308fd4d33ea4</code>。ビルドと入力は<a href="nrfld_lis_adoption_mpi_amr_gate.md">設計資料</a>を参照。</li>
<li>WOR-114論文用integration候補の確認時head：<code>6496242d9</code>。worktreeはclean。Linear上はIn Progressで、正式な固定タグは未確認。今回そのソースと計算成果物は変更していない。</li>
</ul></section>
<p><a href="nrfld_lis_performance_and_collapse_20261201.html">HD/MHD性能、solver構成、collapse追加検証（2026-12-01）</a></p>
<p><a href="nrfld_lis_collapse_solver_matrix_20261201.html">collapseにおけるsolver・前処理の全候補比較と50 step追試（2026-12-01）</a></p>
<p><a href="nrfld_lis_default_and_bicgstab_mg_20261201.html">Lis default判断とBiCGSTAB+MGの50 step・AMR比較（2026-12-01）</a></p>
<footer>Generated from committed CSV files by <code>tst/nrfld_solver_poc/render_lis_summary.py</code>. This report is a record of small experiments, not a production performance claim.</footer>
</main></body></html>'''
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT} ({len(page):,} bytes)")


if __name__ == "__main__":
    main()
