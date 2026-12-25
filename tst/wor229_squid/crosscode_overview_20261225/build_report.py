#!/usr/bin/env python3
"""Build a source-linked, read-only handoff from existing SQUID receipts."""
from __future__ import annotations

import base64
import csv
import html
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLUTO = ROOT / "pluto_hd_squid_20261225"


def rows(path: Path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}"


def interval(row, middle, low, high, digits=3):
    return f"{fmt(row[middle], digits)} [{fmt(row[low], digits)}, {fmt(row[high], digits)}]"


def table(headers, data):
    th = "".join(f"<th>{html.escape(str(x))}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in line) + "</tr>" for line in data)
    return f"<div class='scroll'><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>"


def main():
    trio = {(int(r["nodes"]), r["variant"]): r for r in rows(ROOT / "results/aggregate/trio64_combined_median_iqr.csv")}
    hd_fld = {int(r["nodes"]): r for r in rows(ROOT / "paper_port_20261224/hd_fld_summary.csv")}
    pluto = {int(r["nodes"]): r for r in rows(PLUTO / "remote_receipts/cube_median_iqr.csv")}
    auto = {int(r["nodes"]): r for r in rows(PLUTO / "remote_receipts/median_iqr.csv")}
    weak = rows(ROOT / "crosscode_squid_20261224/weak_median_iqr.csv")
    natural = rows(ROOT / "crosscode_squid_20261224/natural_selected_median_iqr.csv")
    long = rows(ROOT / "crosscode_matched_weak_20261225/remote_receipts/long_median_iqr.csv")
    allocations = rows(PLUTO / "remote_receipts/cube_allocations.csv")

    combined = []
    for n in sorted(pluto):
        p = pluto[n]
        h = trio[n, "hd"]
        combined.append(dict(nodes=n, ranks=64*n, pluto_runs=p["valid_runs"], pluto_allocations=p["valid_allocations"],
                             pluto_median_s=p["median_s_per_step"], pluto_q1_s=p["q1_s_per_step"], pluto_q3_s=p["q3_s_per_step"],
                             pluto_weak_efficiency=p["weak_efficiency"], pluto_mzone_s_rank=p["median_mzone_per_s_per_rank"],
                             pluto_mzone_s_global=p["median_mzone_per_s_global"], athena_hd_runs=h["runs"],
                             athena_hd_median_s=h["median_seconds_per_step"], athena_hd_q1_s=h["q1_seconds_per_step"],
                             athena_hd_q3_s=h["q3_seconds_per_step"],
                             athena_hd_weak_efficiency=float(h["median_weak_efficiency_percent"])/100,
                             pluto_over_athena_hd_ratio=float(p["median_s_per_step"])/float(h["median_seconds_per_step"])))
    with (HERE / "hd_weak_scaling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)

    hd_table = table(["nodes", "ranks", "PLUTO HD s/step, median [Q1,Q3]", "PLUTO weak efficiency", "Athena++ HD s/step, median [Q1,Q3]", "Athena++ weak efficiency", "PLUTO/Athena++ median ratio"], [
        [n, 64*n, interval(pluto[n], "median_s_per_step", "q1_s_per_step", "q3_s_per_step"),
         fmt(pluto[n]["weak_efficiency"]), interval(trio[n,"hd"], "median_seconds_per_step", "q1_seconds_per_step", "q3_seconds_per_step"),
         fmt(float(trio[n,"hd"]["median_weak_efficiency_percent"])/100), fmt(combined[i]["pluto_over_athena_hd_ratio"],2)]
        for i,n in enumerate(sorted(pluto))])
    fld_table = table(["nodes", "Athena++ MHD", "Athena++ MHD+FLD", "Athena++ HD+FLD", "HD+FLD weak efficiency"], [
        [n, interval(trio[n,"mhd"], "median_seconds_per_step", "q1_seconds_per_step", "q3_seconds_per_step"),
         interval(trio[n,"mhd_fld"], "median_seconds_per_step", "q1_seconds_per_step", "q3_seconds_per_step"),
         interval(hd_fld[n], "median_step_seconds", "q1_step_seconds", "q3_step_seconds"), fmt(hd_fld[n]["weak_efficiency"])]
        for n in sorted(pluto)])
    pilot_rows = []
    for r in weak:
        pilot_rows.append([r["code"], r["nodes"], r["validated_runs"], fmt(r["wall_median_s"],2),
                           fmt(r["weak_efficiency"]), fmt(r["max_final_normalized_l2"],4)])
    pilot_table = table(["code", "nodes", "allocations", "process wall s", "within-code T1/TN", "max normalized L2"], pilot_rows)
    natural_table = table(["code", "nodes", "allocations", "process wall s", "within-code T1/TN"], [
        [r["code"], r["nodes"], r["validated_runs"], fmt(r["wall_median_s"],2), fmt(r["weak_efficiency"])] for r in natural])
    long_table = table(["code", "nodes", "runs", "native s/step", "timing definition"], [
        [r["code"],r["nodes"],r["n"],fmt(r["median_step_s"]),r["timer"]] for r in long])
    auto_table = table(["nodes", "auto runs", "auto s/step", "forced cube runs", "forced cube s/step"], [
        [n,auto[n]["valid_runs"],fmt(auto[n]["median_s_per_step"]),pluto[n]["valid_runs"],fmt(pluto[n]["median_s_per_step"])]
        for n in sorted(auto) if n in pluto])
    hours = sum(float(r["node_hours"]) for r in allocations if r["node_hours"])
    png = base64.b64encode((PLUTO / "cube_comparison.png").read_bytes()).decode()
    css = """body{font:16px/1.55 system-ui,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1rem;color:#17212b;background:#fafbfc}h1,h2{line-height:1.2}h2{margin-top:2.2rem;border-bottom:1px solid #d8dee4;padding-bottom:.3rem}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.88rem}td,th{border-bottom:1px solid #d8dee4;padding:.45rem;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#eaf0f5}.scroll{overflow-x:auto}figure{margin:1rem 0}img{width:100%;max-width:960px}figcaption,small{color:#51606e}.note{border-left:4px solid #2671a8;padding:.7rem 1rem;background:#edf5fb}.warn{border-left:4px solid #b56413;padding:.7rem 1rem;background:#fff6e9}code{background:#eaf0f5;padding:.1rem .25rem}a{color:#145b90}li{margin:.3rem 0}"""
    body = f"""<!doctype html><html lang='ja'><meta charset='utf-8'><title>SQUID性能測定の統合整理 | 2026-12-25</title><style>{css}</style><main>
<h1>SQUID性能測定の統合整理</h1><p>2026-12-25現在。論文用固定Athena++、PLUTO HD、RAMSES、MPI-AMRVAC、CASTROの完了済み測定を整理した。値は特記しない限り中央値 [第1四分位, 第3四分位]。PLUTOとAthena++の図も中央値と四分位範囲を表示する。</p>
<p class='note'><strong>現況:</strong> PLUTO cubic weak scalingは1–64ノード、各5独立割当×2プロセス、合計35割当・70/70有効測定。使用量は{hours:.3f} node-hours。SQUIDの現行キューに本系列の実行待ちはない。旧SC256/SC512の保留ジョブは別系列。</p>
<h2>1. HD weak scaling: 同じ64³ cells/rank</h2><p>各ノード64 MPI ranks、各rankに64³セル、固定dt=10⁻⁴、1 warm-up＋90 timed steps。PLUTOはHLLC、RK2、強制64³/rank分割、MPI全rank最大時間。Athena++はHLLC、VL2、rank 0の同期済みcomplete-step時間。PLUTOは10 run/ノード、Athena++は20 run/ノード。従って倍率は同じ物理設定での参考値であり、実装・コンパイラ・計時器を完全に一致させた速度順位ではない。weak efficiency = 各コードのT(1)/T(N)。</p>{hd_table}
<figure><img alt='PLUTOとAthena++のHD weak scaling中央値と四分位範囲' src='data:image/png;base64,{png}'><figcaption>HDの各ノードにおけるcomplete-step時間。中央値と四分位範囲。元図はPLUTOの独立成果物として保存。</figcaption></figure>
<p>PLUTOの64ノード中央値は{fmt(pluto[64]['median_s_per_step'])} s/step、weak efficiencyは{fmt(float(pluto[64]['weak_efficiency'])*100,1)}%。Athena++ HDは{fmt(trio[64,'hd']['median_seconds_per_step'])} s/step、{fmt(float(trio[64,'hd']['median_weak_efficiency_percent']),1)}%。PLUTOの4ノードは8ノードより遅い。有効な遅い値を除外していない。64ノードは5割当のうち4割当がおよそ0.449–0.451秒、1割当がおよそ0.409秒で、ノード配置との相関は見えるが原因は未確定。</p>
<p>PLUTOの64ノードの中央値throughputは{fmt(pluto[64]['median_mzone_per_s_per_rank'])} Mzone/s/rank、{fmt(pluto[64]['median_mzone_per_s_global'],0)} Mzone/s/global。throughputは各試行で64³/Tを求めてから中央値を取った。総セル数は各rank 64³×4096。</p>
<h3>PLUTOの自動分割パイロット（別系列）</h3><p>自動分割はランク局所形状が64³ではなく、割当時期も異なる。強制cubic系列には混ぜない。</p>{auto_table}
<h2>2. Athena++のFLD系列</h2><p>以下はすべてSQUIDの64 ranks/node weak scalingだが、MHD+FLDとHD+FLDは異なる物理系列。PLUTOは公開ソースにFLD実装がないため、PLUTO FLDの実測値は存在しない。complete-step秒/stepを示す。</p>{fld_table}
<p>64ノードのMHD+FLD/MHDの中央値比は{fmt(float(trio[64,'mhd_fld']['median_seconds_per_step'])/float(trio[64,'mhd']['median_seconds_per_step']),2)}。HD+FLDは64ノードで{fmt(hd_fld[64]['median_fld_solve_seconds'])} s/stepがfld_solveに入り、complete stepの約{fmt(float(hd_fld[64]['median_fld_fraction'])*100,1)}%。陰解法時間とMHD/HDの差分は同義ではない。HD+FLDの90-step全rank最大RSSは全試行最大{fmt(float(hd_fld[64]['max_max_rank_rss_kb'])/1024,1)} MiB/rank。</p>
<h2>3. RAMSES・MPI-AMRVAC・CASTRO</h2><p class='warn'><strong>比較の判定:</strong> 周期的LTE sineの1ノード2ステップ試験では初期場は揃ったが、最終輻射場は不一致。t=0.0002のEr範囲はAthena++ 0.6599354–0.6599363、RAMSES 0.5878513–0.7454236、MPI-AMRVAC 0.6029937–0.7266534、CASTRO 0.5874562–0.7463896。よって、この問題でのコード間速度順位やweak scalingを論文へ渡す条件を満たしていない。多ノード統計測定は開始していない。</p>
<p>91-stepの1ノード診断はAthena++、MPI-AMRVAC、CASTROが各1 run。RAMSESの元区間は3ステップで無効、別割当の修復実行は91ステップ完走し2–91ステップのネイティブログ平均が6.119 s/step。時間の定義もコードごとに異なるため、この表は測定状況の記録のみ。</p>{long_table}
<h3>旧・斜め波weak pilot（別問題）</h3><p>各点1割当のみ。各コードでステップ数が異なり、process wallには初期化・出力が含まれる。64 ranks/node、1–8ノード。PLUTOのHD sineや上記HD+FLDとは統合しない。</p>{pilot_table}
<p>同じ斜め波でも、各コードが自然に選ぶ条件でのAthena++とCASTROの追加pilotは以下の別系列。各点1割当で、上表とはブロック設定が異なる。</p>{natural_table}
<h2>4. 解釈と次の判断</h2><ul><li>論文のAthena++ 1–64ノード図には、固定sourceの既存20割当系列を使用できる。HD+FLDの10割当系列も完走済み。PLUTO HDは同じ64³/rankの補助比較として示せる。</li><li>RAMSES、MPI-AMRVAC、CASTROのHD+FLDを同じ図に載せるには、輻射輸送・結合・単位を照合し、2ステップ後の場が一致する入力へ修正した後、各規模の独立割当を行う必要がある。</li><li>PLUTO論文のHDがHD+FLD総時間の40–50%という値は、異なる円盤問題と旧計算機の<strong>strong scaling</strong>での値。今回のHD weak scalingの実測と直接の倍率比較はできない。</li><li>4ノード・64ノードのPLUTOの遅さについては割当・rank配置ごとの生ログを保存済み。ノード固有の原因かどうかは未確認で、現行データだけから原因を断定しない。</li></ul>
<h2>5. 再現元</h2><p>PLUTOはGCC 8.5.0、Intel MPI 2021.8、<code>BaseCPU/2025</code>、<code>-O3</code>、1 thread/rank。Athena++は論文固定commit <code>54494e9ee31c8abf87e2a7b9429748516383dd5d</code>、SQUIDでは<code>icpx</code>を使用。入力・実行ファイルのSHA-256はPLUTOの各run CSV、Athena++の各系列receiptに保存。</p><ul><li><code>pluto_hd_squid_20261225/remote_receipts/cube_runs.csv</code>、<code>cube_allocations.csv</code>、<code>cube_median_iqr.csv</code>、<code>runs/cube_n*/nodefile.txt</code>。再集計は <code>python3 aggregate.py cube</code>。</li><li><code>results/aggregate/trio64_combined_median_iqr.csv</code>：Athena++ HD/MHD/MHD+FLD、20割当/規模。</li><li><code>paper_port_20261224/hd_fld_summary.csv</code>：Athena++ HD+FLD、10試行/規模。</li><li><code>crosscode_matched_weak_20261225/remote_receipts/</code>：1ノード診断と場の検証。</li><li><code>crosscode_squid_20261224/weak_median_iqr.csv</code>と<code>natural_selected_median_iqr.csv</code>：斜め波旧pilot。</li><li>本表の再生成: <code>python3 build_report.py</code>。機械可読なHD比較は <code>hd_weak_scaling.csv</code>。</li></ul>
<p><small>文献: Kolb et al., A&amp;A 559 A80 (2013), §4.6.4: <a href='https://www.aanda.org/articles/aa/pdf/2013/11/aa21499-13.pdf'>原著PDF</a>。数値は同論文の特定設定に限る。</small></p></main></html>"""
    (HERE / "index.html").write_text(body)
    (HERE / "README.md").write_text("# SQUID cross-code handoff, 2026-12-25\n\nOpen `index.html` for the consolidated Japanese report. Regenerate `index.html` and `hd_weak_scaling.csv` with `python3 build_report.py` from this directory. The script reads immutable measured receipts; no jobs are submitted. Its raw sources and interpretation limits are listed in the report.\n")


if __name__ == "__main__":
    main()
