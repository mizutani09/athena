#!/usr/bin/env python3
"""Rebuild the self-contained WOR-236 discussion handoff from archived CSVs."""
import csv
import html
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RUNS = list(csv.DictReader((RESULTS / "run_summary.csv").open()))
OUT = RESULTS / "cost_breakdown.html"

def get(name):
    return next(r for r in RUNS if r["job_id"].endswith("1957497.sqd") and r["run"] == name)

def val(row, key):
    return float(row[key])

def pair(a, m):
    a, m = get(a), get(m)
    total = val(a, "rank0_step_s")
    base = val(m, "rank0_step_s")
    fld = val(a, "fld_solve_s_per_step")
    explicit = val(a, "explicit_integrator_s_per_step") - val(m, "explicit_integrator_s_per_step")
    rest = total - base - fld - explicit
    return dict(total=total, base=base, fld=fld, explicit=explicit,
                rest=rest, extra=total-base, ratio=total/base)

pairs = [pair("02_A", "01_MHD"), pair("09_A", "10_MHD")]
p = {k: sum(x[k] for x in pairs)/2 for k in pairs[0]}
p["ratio"] = p["total"] / p["base"]

def f(x, n=3): return f"{x:.{n}f}"
def pct(x): return f"{100*x:.1f}%"

segments = [("MHD基準", p["base"], "#6485b8"),
            ("FLD solve", p["fld"], "#d66458"),
            ("陽的更新の増分", p["explicit"], "#eca747"),
            ("その他の増分", p["rest"], "#8c9c7b")]
bars = []
x = 0.0
for label, seconds, color in segments:
    width = 780*seconds/p["total"]
    bars.append(f'<rect x="{x:.2f}" y="0" width="{width:.2f}" height="46" fill="{color}"><title>{html.escape(label)}: {seconds:.6f} s/step</title></rect>')
    x += width

profile_path = RESULTS / "profile_summary.csv"
if profile_path.exists():
    rows = list(csv.DictReader(profile_path.open()))
    palette = ["#758cae", "#af99c7", "#d66458", "#e6a245", "#68a5a0", "#9cab72"]
    profile_bars, left = [], 0.0
    for row, color in zip(rows, palette):
        share = float(row["share_of_fld"])
        width = max(0.0, 780*share)
        profile_bars.append(f'<rect x="{left:.2f}" y="0" width="{width:.2f}" height="46" fill="{color}"><title>{html.escape(row["component"])}: {float(row["seconds_per_step"]):.4f} s/step ({pct(share)})</title></rect>')
        left += width
    profile_rows = "".join(
        "<tr><td>"+html.escape(r["component"])+"</td><td>"+f(float(r["seconds_per_step"]),4)+
        "</td><td>"+pct(float(r["share_of_fld"]))+"</td><td>"+
        html.escape(r["definition"])+"</td></tr>" for r in rows)
    profile_html = ("<figure><svg viewBox='0 0 780 46' role='img' aria-label='FLD solve内部の時間内訳'>"+
                    "".join(profile_bars)+"</svg><figcaption>rank 0の30 timed steps、2回の計測版実行の中央値。各区間にマウスを置くと値を表示。</figcaption></figure>"+
                    "<table><thead><tr><th>要素</th><th>秒/step</th><th>FLD solve内の割合</th>"
                    "<th>計時範囲</th></tr></thead><tbody>"+profile_rows+"</tbody></table>")
    spread_path = RESULTS / "profile_rank_spread.csv"
    if spread_path.exists():
        reduction = next(r for r in csv.DictReader(spread_path.open())
                         if r["component"] == "FGMRES global reductions")
        profile_html += ("<p>全rankのreduction時間中央値は"+
                         f(float(reduction["all_rank_median_s"]),4)+
                         "秒/stepで、rank 0の値より小さい。rank 0の値は全体同期での待機を含む。</p>")
    ab_path = RESULTS / "profile_ab.csv"
    if ab_path.exists():
        ab = [r for r in csv.DictReader(ab_path.open()) if int(r["timed_steps"]) == 30]
        original = median(float(r["complete_step_s"]) for r in ab if r["variant"] == "original")
        instrumented = median(float(r["complete_step_s"]) for r in ab if r["variant"] == "profile")
        profile_html += (f"<p>同一割当の元版は{f(original,4)}秒/step、計測版は"
                         f"{f(instrumented,4)}秒/step（各2回の中央値）。この比較では"
                         "タイマー追加の系統的な負荷は検出できませんでした。</p>")
else:
    profile_html = "<p>内部計時のSQUIDジョブは準備中です。完走後にここへ追記します。</p>"

identity = (f'{f(p["total"],6)} = {f(p["base"],6)} + {f(p["fld"],6)}'
            f' + {f(p["explicit"],6)} + {f(p["rest"],6)}')
content = f'''<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WOR-236 SQUID FLD計算コスト分解</title>
<style>body{{font-family:system-ui,sans-serif;line-height:1.6;color:#243047;max-width:1040px;margin:2rem auto;padding:0 1rem;background:#f5f7fb}}main{{background:white;border-radius:12px;padding:1.8rem;box-shadow:0 2px 16px #14244412}}h1{{margin-top:0}}h2{{border-bottom:1px solid #d8e0eb;padding-bottom:.3rem;margin-top:2rem}}.lead{{font-size:1.15rem}}.stat{{display:flex;gap:1rem;flex-wrap:wrap}}.stat>div{{background:#edf3fa;padding:.8rem 1.2rem;border-radius:8px;min-width:140px}}.stat strong{{font-size:1.4rem;display:block}}.equation{{background:#eef4fc;padding:1rem;overflow:auto;font-family:ui-monospace,monospace;border-radius:6px}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{border-bottom:1px solid #dde3ed;text-align:left;padding:.45rem}}th{{background:#edf3fa}}.note{{font-size:.92rem;color:#53637c}}svg{{max-width:100%}}a{{color:#235a9c}}</style></head><body><main>
<h1>SQUIDでのFLD追加コスト</h1><p class="lead">64 MPI ranks、各rankに64³セル、固定dt=10⁻⁴。MHDとMHD+FLDを同じ1-node allocationで交互に計測した比較です。</p>
<div class="stat"><div><strong>{f(p['ratio'],2)}倍</strong>MHD+FLD / MHD</div><div><strong>{pct(p['fld']/p['extra'])}</strong>追加時間のうちFLD solve</div><div><strong>{pct(p['explicit']/p['extra'])}</strong>追加時間のうち陽的更新の増分</div></div>
<h2>倍率と時間内訳は同じデータで閉じる</h2><p>rank 0のcomplete step時間を使用。ジョブ1957497.sqdの前後2組から各項の秒/stepを算術平均しました。</p>
<div class="equation">T(MHD+FLD) = T(MHD) + T(FLD solve) + ΔT(explicit) + ΔT(other)<br>{identity} s/step<br>T(MHD+FLD)/T(MHD) = 1 + {f(p['fld']/p['base'],4)} + {f(p['explicit']/p['base'],4)} + {f(p['rest']/p['base'],4)} = {f(p['ratio'],4)}</div>
<figure><svg viewBox="0 0 780 46" role="img" aria-label="MHD+FLDのstep時間内訳">{''.join(bars)}</svg><figcaption>左からMHD基準、FLD solve、陽的更新の増分、その他の増分。各区間にマウスを置くと秒/stepを表示。</figcaption></figure>
<table><thead><tr><th>要素</th><th>秒/step</th><th>追加時間に対する割合</th></tr></thead><tbody>
<tr><td>MHD基準</td><td>{f(p['base'],6)}</td><td>—</td></tr>
<tr><td>FLD solve</td><td>{f(p['fld'],6)}</td><td>{pct(p['fld']/p['extra'])}</td></tr>
<tr><td>陽的更新の増分</td><td>{f(p['explicit'],6)}</td><td>{pct(p['explicit']/p['extra'])}</td></tr>
<tr><td>その他の増分</td><td>{f(p['rest'],6)}</td><td>{pct(p['rest']/p['extra'])}</td></tr>
<tr><th>合計 MHD+FLD</th><th>{f(p['total'],6)}</th><th>追加 {f(p['extra'],6)}</th></tr></tbody></table>
<p class="note">ΔT(other) は独立した計算機能を表す量ではなく、prepare/sync/finish、その他のphase差、計時の端数をまとめた差分です。MHD+FLDとMHDの総時間差をそのまま陰解法時間とは呼びません。</p>
<h2>FLD solveの内部</h2>{profile_html}
<p class="note">内部区間は階層的に計測し、親区間から子区間を差し引いて重複を除きました。MGとSchur作用素の時間には各処理が呼ぶ通信・待機も含まれます。「FGMRES global reductions」は直交化等で直接呼ぶMPI_Allreduceのみで、MG内の通信を含みません。したがって通信全体の費用をこの行だけで推定できません。</p>
<h2>話し合い用の解釈</h2><p>この3D連成weak-scaling問題では、FLD導入による追加時間の主因は陰的求解です。陽的更新もMHD単体より重くなり、追加時間の約2割を占めます。内部計時は各rankの壁時計を集計するため、MPI待機を含む区間があります。測定された区間をCPU演算だけの費用とは解釈しません。</p>
<p>元データ：<a href="run_summary.csv">run_summary.csv</a>、<a href="profile_summary.csv">profile_summary.csv</a>、<a href="profile_rank_spread.csv">profile_rank_spread.csv</a>、<a href="profile_ab.csv">profile_ab.csv</a>、<a href="profile_archive.tar.gz">計測生ログ</a>。再生成：<code>python3 tst/wor236_squid/build_cost_report.py</code>。</p>
</main></body></html>'''
OUT.write_text(content)
print(OUT)
