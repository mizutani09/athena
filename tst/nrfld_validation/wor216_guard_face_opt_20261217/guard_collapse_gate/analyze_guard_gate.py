#!/usr/bin/env python3
"""Summarize the archived WOR-231 guarded-interface collapse gate."""
import csv
import html
import re
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RUNS = [
    ("post16_failed", "wor231_wor216_guard_ready_gate_20261217", 366649, 0),
    ("post0_one", "wor231_wor216_guard_ready_post0_20261217", 366701, 1),
    ("post0_ten", "wor231_wor216_guard_ready_post0_10step_20261217", 366702, 10),
    ("post0_100a", "wor231_wor216_guard_ready_post0_100a_20261217", 366772, 100),
    ("post0_100b", "wor231_wor216_guard_ready_post0_100b_20261217", 366773, 100),
]
FIELDS = {
    0: "time", 15: "rho_max", 19: "Tgas_max", 20: "Trad_max",
    22: "gas_mass", 23: "divB_max", 30: "Eint_gas_cgs",
    31: "Ekin_gas_cgs", 32: "Emag_cgs", 33: "Erad_tot_cgs",
}


def value(line, key):
    m = re.search(r"\b" + re.escape(key) + r"=([^ ]+)", line)
    return float(m.group(1).rstrip(",")) if m else None


def history(path):
    return [list(map(float, line.split())) for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def summarize(tag, directory, job, expected):
    p = RAW / directory
    lines = (p / "run.log").read_text().splitlines()
    nr = [x for x in lines if x.startswith("[NR] status=converged")
          and value(x, "iterations") > 0]
    fg = [x for x in lines if x.startswith("[LINEAR_FGMRES]")]
    failed = next((x for x in lines if x.startswith("Newton-Raphson solve failed:")), "")
    tmin = [value(x, "Tmin_K") for x in lines
            if x.startswith("[WOR92_OPACITY_ACCEPTED]")]
    config = next((x for x in lines if x.startswith("[SCHUR_DRIVER]")), "")
    opacity = next((x for x in lines if x.startswith("FLD_OPACITY_DIAGNOSTICS")), "")
    final = re.search(r"time=([^ ]+) cycle=(\d+)", "\n".join(lines[-30:]))
    provenance = next(p.glob("provenance_*.txt"))
    binary = re.search(r"([0-9a-f]{64})  bin/athena", provenance.read_text())
    row = {
        "tag": tag, "job": job, "expected_steps": expected,
        "post_schur_smooth": int(value(config, "post_schur_smooth")),
        "accepted_steps": len(nr),
        "final_cycle": int(final.group(2)) if final else "",
        "newton_iterations": int(sum(value(x, "iterations") for x in nr)
                                 + (value(failed, "iterations") or 0)),
        "max_final_nonlinear_residual": max((value(x, "final_max") for x in nr),
                                            default=value(failed, "final_max") or ""),
        "fgmres_solves": len(fg),
        "fgmres_iterations": int(sum(value(x, "iterations") for x in fg)),
        "max_true_linear_relative_residual": max((value(x, "relative_residual") for x in fg), default=""),
        "mg_vcycles": int(sum(value(x, "mg_vcycles") for x in fg)),
        "minimum_accepted_T_K": min(tmin) if tmin else "",
        "full_tangential_retry": sum(x.startswith("[NR_TANGENTIAL_FULL_RETRY]") for x in lines),
        "fatal_records": sum("FATAL ERROR" in x for x in lines),
        "opacity_diagnostics": opacity,
        "binary_sha256": binary.group(1),
        "restart_verified_by_job": (p / "status.txt").exists(),
    }
    return row


def main():
    global RAW
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW,
                        help="Directory containing the archived run directories")
    RAW = parser.parse_args().raw
    rows = [summarize(*run) for run in RUNS]
    with (ROOT / "run_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    guard = history(RAW / RUNS[-1][1] / "output/w231_w216_guard.hst")[-1]
    baseline = history(RAW / "wor231_native_retry_long_20261217/segments/w231r_0000/output/w231r_0000.hst")
    before, end = baseline[-2:]
    weight = (guard[0] - before[0]) / (end[0] - before[0])
    comparisons = []
    for index, name in FIELDS.items():
        interp = before[index] + weight * (end[index] - before[index])
        comparisons.append({
            "quantity": name, "guard_c20085": guard[index],
            "two_point_c20085": end[index],
            "relative_difference_same_cycle": (guard[index] - end[index]) / end[index],
            "two_point_interpolated_to_guard_time": interp,
            "relative_difference_time_adjusted": (guard[index] - interp) / interp,
        })
    with (ROOT / "two_point_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=comparisons[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparisons)

    selected = ["time", "rho_max", "Tgas_max", "Trad_max", "gas_mass", "Erad_tot_cgs"]
    comparison_table = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in (
            c["quantity"], f'{c["guard_c20085"]:.9g}',
            f'{c["two_point_c20085"]:.9g}',
            f'{100*c["relative_difference_same_cycle"]:.5g}%')) + "</tr>"
        for c in comparisons if c["quantity"] in selected)
    run_table = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in (
            r["job"], r["post_schur_smooth"], r["accepted_steps"],
            r["final_cycle"], r["newton_iterations"], r["fgmres_iterations"],
            r["max_final_nonlinear_residual"])) + "</tr>" for r in rows)
    doc = f"""<!doctype html><html lang="ja"><meta charset="utf-8">
<title>WOR-216/231 guarded interface collapse gate</title>
<style>body{{font:16px/1.65 sans-serif;max-width:1100px;margin:3rem auto;padding:0 1rem;color:#1d2530}}
h1,h2{{line-height:1.25}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem}}
th,td{{border:1px solid #bbc4cc;padding:.35rem .55rem;text-align:right}}th:first-child,td:first-child{{text-align:left}}
th{{background:#edf3f7}}code{{background:#f1f3f5;padding:.1rem .3rem}}.note{{background:#fff4dd;padding:1rem}}</style>
<h1>Guard付き粗細界面補間：実collapse checkpoint検証</h1>
<p>WOR-231のMHD・tabulated EoS/opacity・動的AMR、c19885 checkpointから同じバイナリ・同じsolver許容値で再開した。5 XD nodes、320 MPI ranks。guardを有効にした状態で、restartに保存されていた後段平滑化16回と、明示的に0回へ変更した場合を比較した。</p>
<h2>計算結果</h2><table><tr><th>Slurm job</th><th>post平滑化</th><th>受理step</th><th>最終cycle</th><th>Newton反復計</th><th>FGMRES反復計</th><th>最大最終非線形残差</th></tr>{run_table}</table>
<p>post=16は最初のステップでNewton stagnation、最終restartなし。post=0はc20085まで200 stepを受理した。100-stepの各区間でNewtonは全step 3反復、FGMRESは計3070/3107反復、真の線形相対残差の最大値は9.93×10⁻⁷/9.98×10⁻⁷（target 10⁻⁶）。最大最終非線形残差は4.84×10⁻⁶/1.46×10⁻⁶（許容10⁻⁵）。MG V-cycleは各900。full-solve fallbackは0、opacityの範囲外・clamp・非正・非有限はすべて0。受理stepの最小Tgasは両区間とも約13.9974 K。</p>
<div class="note">重要：旧checkpointは <code>nrfld/post_mg_smooth=16</code> を保存している。guard有効時に新しい既定値0を設定しても、restartの保存値が優先される。この比較では旧名キーをコマンドラインから0へ変更した。post=16とpost=0の実行バイナリSHAは同一（<code>{rows[0]['binary_sha256']}</code>）。</div>
<h2>既存two-point継続との比較（cycle 20085）</h2><table><tr><th>量</th><th>guard</th><th>two-point</th><th>同cycleの相対差</th></tr>{comparison_table}</table>
<p>両者の物理時刻はguard {guard[0]:.12g}、two-point {end[0]:.12g}で、完全には一致しない。近接するtwo-point history 2点をguard時刻へ線形補間した参考値も <code>two_point_comparison.csv</code> に保存した。異なる界面作用素の軌道差であり、同値性や誤差収束の証明ではない。全エネルギーは重力・境界流束を含むため、この表だけから保存誤差を判定しない。</p>
<h2>再現性と採用判断</h2><p>raw/に入力代わりのrestart実行script、build/provenance、全run.log、history、source manifestを保存した。大容量restart/HDF原本はXDの <code>/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/</code> に保持。ソースはWOR-231のf173246c基盤にWOR-216 guarded候補とPR #21の2変更を隔離移植したもので、publication固定版そのものではない。production defaultは未変更。</p>
<p>判定：このcheckpointではguard＋post=0が200 stepにわたり収束し、post=16の再現可能な停滞を解消した。規定化には、既存restartの設定移行、他の厳しいcheckpoint、長期の物理解と保存性の確認を残す。</p></html>"""
    (ROOT / "report_ja.html").write_text(doc)


if __name__ == "__main__":
    main()
