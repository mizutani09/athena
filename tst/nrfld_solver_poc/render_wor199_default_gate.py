#!/usr/bin/env python3
"""Render the archived WOR-199 default and BiCGSTAB+MG decision evidence."""

import csv
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tst/nrfld_solver_poc"
OUT = ROOT / "doc/nrfld_lis_default_and_bicgstab_mg_20261201.html"


def rows(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(headers, entries):
    head = "".join(f"<th>{html.escape(x)}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row)
                   + "</tr>" for row in entries)
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


perf = rows("wor199_default_gate_performance_20261201.csv")
ideal = rows("wor199_bicg_mg_ideal_50step_20261201.csv")
amr = rows("wor199_bicg_mg_table_constant_2step_20261201.csv")
loose = rows("wor199_bicg_mg_table_tol1e5_2step_20261201.csv")
legacy = rows("wor199_bicg_mg_table_legacy_2step_20261201.csv")
legacy_guard = rows("wor199_bicg_mg_table_legacy_guard_2step_20261201.csv")
perf_table = table(["物理", "再試行", "内製 s/step", "Lis s/step", "高速化", "反復数", "最大真残差", "最終場差"], [
    [r["case"], r["repeat"], f'{float(r["native_seconds_per_step"]):.3f}',
     f'{float(r["lis_seconds_per_step"]):.3f}', f'{float(r["speedup"]):.2f}×',
     r["linear_iterations"], f'{float(r["lis_max_true_residual"]):.2e}',
     f'{float(r["final_field_scaled_difference"]):.2e}'] for r in perf])
ideal_table = table(["Solver / 前処理", "完了", "秒", "反復数", "最大真残差", "RSS MiB", "基準との差"], [
    [r["case"], r["passed"], f'{float(r["elapsed_seconds"]):.2f}',
     r["linear_iterations"], f'{float(r["max_true_linear_residual"]):.2e}',
     f'{float(r["peak_process_rss_mib"]):.1f}',
     f'{float(r["max_field_scaled_diff_vs_native"]):.2e}'] for r in ideal])
amr_table = table(["Solver / 前処理", "coarse", "許容真残差", "完了", "秒", "反復数", "最大真残差", "失敗理由"], [
    [r["case"], "direct", "1e-6", r["passed"], f'{float(r["elapsed_seconds"]):.2f}',
     r["linear_iterations"], f'{float(r["max_true_linear_residual"]):.2e}' if r["max_true_linear_residual"] else "未計算",
     r["failure"] or "—"] for r in amr] + [
    [r["case"], "direct", "1e-5", r["passed"], f'{float(r["elapsed_seconds"]):.2f}',
     r["linear_iterations"], f'{float(r["max_true_linear_residual"]):.2e}',
     r["failure"] or "—"] for r in loose] + [
    [r["case"], "legacy", "1e-6", r["passed"], f'{float(r["elapsed_seconds"]):.2f}',
     r["linear_iterations"], f'{float(r["max_true_linear_residual"]):.2e}' if r["max_true_linear_residual"] else "未計算",
     r["failure"] or "—"] for r in legacy] + [
    [r["case"] + " (新ガード)", "legacy", "1e-6", r["passed"],
     f'{float(r["elapsed_seconds"]):.2f}', r["linear_iterations"],
     f'{float(r["max_true_linear_residual"]):.2e}', r["failure"] or "—"]
    for r in legacy_guard])

bars = []
for case, title in (("hd_fld", "HD+FLD"), ("mhd_fld", "MHD+FLD")):
    sample = [r for r in perf if r["case"] == case]
    n = sum(float(r["native_seconds_per_step"]) for r in sample) / len(sample)
    l = sum(float(r["lis_seconds_per_step"]) for r in sample) / len(sample)
    bars.append(f"<div class='barlabel'>{title}（2回平均、秒/step）</div>"
                f"<div class='bar native' style='width:{n/4.2*100:.1f}%'>内製 {n:.2f}</div>"
                f"<div class='bar lis' style='width:{l/4.2*100:.1f}%'>Lis {l:.2f}</div>")

OUT.write_text(f"""<!doctype html><html lang='ja'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>WOR-199: Lis defaultとBiCGSTAB+MGの判定</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1100px;margin:auto;padding:28px;color:#183044;background:#f7fafc}}
h1,h2{{color:#12395c}}section{{background:white;padding:22px;margin:18px 0;border-radius:12px;box-shadow:0 2px 8px #1232}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{border-bottom:1px solid #dce5ec;padding:8px;text-align:left;white-space:nowrap}}th{{background:#eaf2f8}}
.bar{{box-sizing:border-box;color:white;padding:4px 10px;border-radius:4px;margin:3px 0;min-width:110px}}.native{{background:#57748a}}.lis{{background:#167f85}}.barlabel{{margin-top:15px;font-weight:600}}
.note{{background:#fff3d9;padding:10px;border-left:4px solid #bf801b}}code{{background:#edf2f5;padding:1px 4px}}a{{color:#156781}}</style></head><body>
<h1>Lis defaultとBiCGSTAB+MGの判定</h1><p>WOR-199 / 2026-12-01。すべて独立実験worktreeの小規模ローカルMPI 2 rank試験。論文用WOR-114ソースは変更していない。</p>
<section><h2>1. 同一バイナリの16 step比較</h2><p>64³、16³ block、warmup 2 + 測定16 step、2回。各ペアは物理設定・バイナリ・48線形解法・318反復が一致し、最終場差は約6.1×10⁻¹⁶。以下は全ステップの経過時間であり、線形解法だけの時間ではない。</p>
{''.join(bars)}{perf_table}<p class='note'>LisはHD+FLDで1.26–1.48倍、MHD+FLDで1.21–1.35倍速い。一方、既存shock tubeの長めの計時はほぼ同等で実行間変動があるため、全入力の暗黙のdefault変更にはまだ十分な根拠がない。</p></section>
<section><h2>2. collapse、ideal EOS、uniform 50 step</h2><p>32³ root、MPI 2 rank、真残差目標1e-8、全候補同一バイナリ。50 stepを完了し、最終密度・圧力・放射エネルギーは有限かつ正。</p>{ideal_table}<p>BiCGSTAB+MGは27%少ない反復数で内製FGMRES+MGより19%短時間だが、Lis FGMRES+MGより20%遅い。BiCGSTAB+Jacobiはこのケースで最短だが反復数は約3倍であり、汎用の推奨にはしない。</p></section>
<section><h2>3. collapse、table EOS、AMR 2 step</h2><p>32³ root、MPI 2 rank、定数AMR補正補間、MG 2 V-cycle。1e-6を同条件で比較。BiCGSTAB+MGと直接coarse解法の組み合わせは最初の線形解法の85反復目に<code>LIS_BREAKDOWN=2</code>。新しい診断で失敗時の独立真残差2.0577776e-6を測定した。</p>{amr_table}<p class='note'>従来のcoarse-grid平滑化（legacy）ならBiCGSTAB+MGは2 stepを2回完了し、真残差はすべて1e-6以下。59.2–64.5秒で、直接coarse解法のLis FGMRES+MG（43.3秒）より遅い。最終場の成分別最大スケール差は2.60e-10。同じlegacy条件のFGMRES+MGは反復上限で停止した。直接coarse解法で1e-5に緩めたBiCGSTAB+MGも完了したが、精度条件が異なる。V-cycleを1回にした試験は反復上限で失敗。</p></section>
<section><h2>4. AMR失敗の診断</h2><p>隔離コピーのLis 2.1.26に一時ログを入れて同じ入力を再実行した。BiCGSTABは85反復目に再帰残差7.9502383e-7で成功を宣言したが、Lisの事後再計算は2.0577776e-6だった。そのためLisは成功を<code>LIS_BREAKDOWN</code>へ訂正した。Lisが最終表示する残差は事後再計算値であり、先行する再帰残差とは異なる。Athena++側でも同じ真残差を独立計算した。</p>
<div class='scroll'><table><thead><tr><th>試験</th><th>再帰残差</th><th>事後真残差</th><th>結果</th></tr></thead><tbody>
<tr><td>元の許容値1e-6</td><td>7.95e-7</td><td>2.06e-6</td><td>失敗、85反復</td></tr>
<tr><td>許容値を1e-7へ厳格化</td><td>9.97e-8</td><td>1.90e-6</td><td>失敗、103反復</td></tr>
<tr><td>真残差から最大2回再始動</td><td>次のNewton線形解法でも乖離</td><td>最終試行1.50e-7（元の右辺基準）</td><td>2 step未完了、60.6秒</td></tr></tbody></table></div>
<p>加法性の相対誤差はSchur演算子9.50e-17、直接coarse解法付きMG 2.24e-9、従来のcoarse平滑化付きMG 5.36e-16。同じ入力への前処理を繰り返した出力はbitwise一致した。状態の持ち越しは観測されず、直接coarse解法の組み合わせで数値的な非加法性が大きくなった。今回のプローブだけで残差乖離の寄与を一意には分解できない。</p></section>
<section><h2>5. 採用判断と適用条件</h2><ul>
<li>Lisを選んだ場合の未指定method/preconditionerは<code>fgmres</code>+<code>mg_vcycle</code>に変更する。1 step smokeで設定と真残差を確認済み。<code>nrfld/linear_solver</code>の既定値<code>mg</code>は維持し、Lisなしビルドも通す。</li>
<li>Lis BiCGSTAB+MGは<code>lis_allow_fixed_mg_bicgstab=true</code>、FAS off、residual-minimizing prolongation off、AMRでは定数補正補間と<code>coarse_solver=legacy</code>を要求する。uniform 50 stepとAMR 2 stepは成功したが、AMRではLis FGMRES+MGより遅く、default候補にはしない。</li>
<li>標準BiCGSTABは固定線形前処理を前提とする。MG状態のリセットと固定V-cycleだけでは、直接coarse解法を含むAMRケースの残差一致を確保できなかった。失敗時の独立真残差を記録する改善を加えた。自動再始動は性能と完走性の両面から導入しない。</li>
<li>全NR-FLD入力のdefault変更は、AMR/table EOS、長めのshock tube、複数MPI配置での安定性と速度がそろってから判断する。</li></ul>
<p>根拠: <a href='https://www.ssisc.org/lis/lis-manual-en.pdf'>Lis 2.1.26 manual</a>、<a href='https://petsc.org/release/manualpages/KSP/KSPFGMRES/'>PETSc FGMRES</a>、<a href='https://petsc.org/release/manualpages/KSP/KSPFBCGS/'>PETSc flexible BiCGSTAB</a>。</p></section>
<section><h2>再現資料</h2><p>表の原データ: <code>tst/nrfld_solver_poc/wor199_default_gate_performance_20261201.csv</code>、<code>wor199_bicg_mg_ideal_50step_20261201.csv</code>、<code>wor199_bicg_mg_table_constant_2step_20261201.csv</code>、<code>wor199_bicg_mg_table_tol1e5_2step_20261201.csv</code>、<code>wor199_bicg_mg_table_legacy_2step_20261201.csv</code>、<code>wor199_bicg_mg_table_legacy_guard_2step_20261201.csv</code>。診断値と入力・バイナリ・ログのSHAは<code>wor199_bicg_mg_diagnostics_20261201.json</code>に記録。隔離したLis診断コードは本リポジトリにも依存物にも含めていない。<a href='nrfld_lis_collapse_solver_matrix_20261201.html'>全solver/preconditioner collapse比較</a>も参照。</p></section></body></html>""", encoding="utf-8")
print(OUT)
