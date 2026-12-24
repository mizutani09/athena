#!/usr/bin/env python3
"""Generate a self-contained, offline SQUID performance status dashboard."""
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
OUT = HERE / 'squid_performance_status_20261224.html'


def rows(name):
    with (HERE / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def num(value):
    return float(value) if value not in ('', None) else None


def when(value):
    value = value.replace(',', '.')
    value = re.sub(r'(\.\d{6})\d+([+-]\d\d:\d\d)$', r'\1\2', value)
    return datetime.fromisoformat(value)


def make_data():
    weak = []
    labels = {'hd': 'HD', 'mhd': 'MHD', 'mhd_fld': 'MHD+FLD', 'hd_fld': 'HD+FLD'}
    for row in rows('weak_summary.csv'):
        weak.append(dict(variant=row['variant'], label=labels[row['variant']],
                         nodes=int(row['nodes']), ranks=int(row['ranks']),
                         n=int(row['complete_runs']),
                         median=float(row['median_complete_step_seconds']),
                         q1=float(row['q1_complete_step_seconds']),
                         q3=float(row['q3_complete_step_seconds']),
                         rate=float(row['median_throughput_mzone_s_rank']),
                         rq1=float(row['q1_throughput_mzone_s_rank']),
                         rq3=float(row['q3_throughput_mzone_s_rank']),
                         efficiency=float(row['weak_efficiency']),
                         cohort='既存3系列：同一allocation内で対応、各20件',
                         provisional=False))
    for row in rows('new_summary.csv'):
        if row['series'] != 'hd_fld_weak':
            continue
        weak.append(dict(variant='hd_fld', label='HD+FLD',
                         nodes=int(row['nodes']), ranks=int(row['ranks']),
                         n=int(row['complete_runs']),
                         median=float(row['median_step_seconds']),
                         q1=float(row['q1_step_seconds']),
                         q3=float(row['q3_step_seconds']),
                         rate=float(row['median_throughput_mzone_s_rank']),
                         rq1=float(row['q1_throughput_mzone_s_rank']),
                         rq3=float(row['q3_throughput_mzone_s_rank']),
                         efficiency=float(row['weak_efficiency']),
                         cohort='追加HD+FLD：別allocation、目標各10件',
                         provisional=int(row['complete_runs']) < 10))
    weak.sort(key=lambda r: (r['nodes'], r['variant']))
    strong = []
    for row in rows('smr5_summary.csv'):
        strong.append(dict(nodes=int(row['nodes']), ranks=int(row['ranks']),
                           n=int(row['complete_runs']),
                           median=float(row['median_max_rank_step_seconds']),
                           q1=float(row['q1_max_rank_step_seconds']),
                           q3=float(row['q3_max_rank_step_seconds']),
                           speedup=float(row['speedup_max_rank']),
                           efficiency=float(row['efficiency_max_rank']),
                           blocks=f"{row['block_count_min']}–{row['block_count_max']}",
                           rss_mib=float(row['median_peak_rank_rss_kb']) / 1024,
                           rss_max_mib=float(row['max_peak_rank_rss_kb']) / 1024))
    gaussian = []
    for row in rows('gaussian_summary.csv'):
        gaussian.append(dict(series=row['series'], mesh=row['mesh'],
                             method=row['method'], n=int(row['complete_runs']),
                             median=num(row['median_first_solve_seconds'])
                             if row['series'] == 'first_solve'
                             else num(row['median_max_rank_complete_step_seconds']),
                             q1=num(row['q1_first_solve_seconds'])
                             if row['series'] == 'first_solve'
                             else num(row['q1_max_rank_complete_step_seconds']),
                             q3=num(row['q3_first_solve_seconds'])
                             if row['series'] == 'first_solve'
                             else num(row['q3_max_rank_complete_step_seconds']),
                             iterations=num(row['median_first_solve_iterations']),
                             q=num(row['median_first_solve_q']),
                             residual=num(row['max_first_solve_true_residual'])))
    practical = []
    for row in rows('practical_summary.csv'):
        practical.append(dict(method=row['method'], restart=int(row['restart']),
                              attempted=int(row['attempted']),
                              completed=int(row['completed']),
                              cap=int(row['fgmres_400_cap']),
                              median=num(row['median_max_rank_step_seconds']),
                              q1=num(row['q1_max_rank_step_seconds']),
                              q3=num(row['q3_max_rank_step_seconds']),
                              iterations=num(row['median_iterations_per_solve']),
                              residual=num(row['median_cap_true_residual'])))
    hd_runs = [r for r in rows('new_runs.csv') if r['series'] == 'hd_fld_weak']
    pass_runs = [r for r in hd_runs if r['status'] == 'PASS']
    failed_runs = [r for r in hd_runs if r['status'].startswith('FAIL')]
    def hours(group):
        return sum(int(r['nodes']) * (when(r['end']) - when(r['start'])).total_seconds() / 3600
                   for r in group if r['start'] and r['end'])
    return dict(weak=weak, strong=strong, gaussian=gaussian,
                practical=practical, snapshot=dict(
                    generated=datetime.now(ZoneInfo('Asia/Tokyo')).strftime('%Y-%m-%d %H:%M JST'),
                    hd_pass=len(pass_runs), hd_fail=len(failed_runs),
                    pass_hours=hours(pass_runs), fail_hours=hours(failed_runs),
                    queued_4096=['1952624', '1952631', '1952638', '1952645', '1952652'],
                    old_allrank_scan='1952661',
                    failure='1952648: 600秒上限で88/91 cycle、補充1952700は完走',
                    source_commit='54494e9ee31c8abf87e2a7b9429748516383dd5d',
                    src_tree='62db17d416cd7f2e733b134d95f939a7c33746cf',
                    hd_input_sha256='617918c0d98619b3e63d632069ddabf99332fb63e001da52f9ad20ea77d9927f'))


HTML = r'''<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SQUID | Athena++ NR-FLD 性能測定の現状</title>
<style>
:root{color-scheme:light;--ink:#172839;--muted:#5c6d7c;--line:#d8e2e9;--paper:#fff;--bg:#f3f6f8;--hd:#177e89;--mhd:#5157a5;--hdf:#d47b20;--mf:#aa3b65}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI",sans-serif;line-height:1.55}header{background:linear-gradient(120deg,#112c45,#184b62);color:white;padding:38px max(22px,calc((100vw - 1180px)/2)) 32px}h1{font-size:clamp(1.55rem,3vw,2.35rem);line-height:1.2;margin:5px 0 12px}h2{font-size:1.25rem;margin:0 0 12px}h3{font-size:1rem;margin:0 0 10px}.eyebrow{letter-spacing:.09em;text-transform:uppercase;font-size:.77rem;opacity:.85}.lead{max-width:850px;color:#d9eaf1;margin:0}.meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.pill{border:1px solid #a8cbd6;border-radius:999px;padding:5px 11px;font-size:.78rem;color:#e7f5f9}main{max-width:1180px;margin:auto;padding:24px 22px 56px}.banner{background:#fff5e8;border-left:5px solid #dc8a27;padding:15px 18px;border-radius:8px;margin:0 0 20px}.banner strong{color:#824b04}.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:22px}.metric{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:17px}.metric .k{font-size:.81rem;color:var(--muted)}.metric .v{font-size:1.65rem;font-weight:700;line-height:1.18;margin:4px 0}.metric .s{font-size:.76rem;color:var(--muted)}section{margin:22px 0 28px}.panel{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:21px;box-shadow:0 2px 10px #1231}.twocol{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}.wide{grid-column:1/-1}.small{font-size:.82rem;color:var(--muted)}.chart{width:100%;height:auto;min-height:300px;display:block}.chart text{font-family:inherit}.legend{display:flex;flex-wrap:wrap;gap:9px 15px;margin:3px 0 10px}.legend label{display:inline-flex;align-items:center;gap:6px;font-size:.84rem;cursor:pointer}.swatch{width:11px;height:11px;border-radius:50%;display:inline-block}.scroll{overflow-x:auto}.data{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.85rem;white-space:nowrap}.data th,.data td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right}.data th:first-child,.data td:first-child{text-align:left}.data thead{background:#edf3f6}.data tbody tr:hover{background:#f6fafb}.data .partial{background:#fff7e9}.note{padding:11px 13px;background:#eef6f7;border-radius:7px;font-size:.83rem;margin-top:13px}.warn{background:#fff5e8}details{margin-top:12px}summary{cursor:pointer;font-weight:600}code{font-size:.9em;background:#edf1f4;padding:1px 4px;border-radius:4px;overflow-wrap:anywhere}a{color:#086d81}ul{padding-left:1.25rem}li{margin:5px 0}.foot{border-top:1px solid var(--line);padding-top:16px;color:var(--muted);font-size:.78rem}.axis{fill:#5c6d7c;font-size:12px}.grid{stroke:#e4ebef;stroke-width:1}.axisline{stroke:#8ca2af;stroke-width:1.3}.whisker{stroke-width:2}.seriesline{fill:none;stroke-width:2.5}.dot{stroke-width:2}.ideal{stroke:#8597a4;stroke-width:1.8;stroke-dasharray:6 5;fill:none}.pending{color:#955408;font-weight:700}@media(max-width:800px){.cards,.twocol{grid-template-columns:repeat(2,minmax(0,1fr))}.wide{grid-column:1/-1}}@media(max-width:570px){.cards,.twocol{grid-template-columns:1fr}.panel{padding:15px}.metric .v{font-size:1.4rem}}@media print{body{background:white}header{print-color-adjust:exact}.panel,.metric{box-shadow:none;break-inside:avoid}section{break-inside:avoid}}
</style>
</head>
<body>
<header><div class="eyebrow">Athena++ NR-FLD · SQUID CPU</div><h1>性能測定の現状</h1><p class="lead">論文用固定ソースの再現性評価と弱・強スケーリング。図は各割当の中央値を点、四分位範囲（Q1–Q3）を棒で示します。有効な遅い測定値も保持しています。</p><div class="meta"><span class="pill" id="asof"></span><span class="pill">64 MPI ranks/node · 1 thread/rank</span><span class="pill">固定 publication source</span><span class="pill">論文の採用図・本文は未変更</span></div></header>
<main>
<div class="banner"><strong>4096 ranks の HD+FLD は暫定値です。</strong> 5/10割当が完走し、残り5件は実行待ちです。全 rank 最大計時・RSS の走査は全件完走後に行います。</div>
<div class="cards"><div class="metric"><div class="k">HD+FLD 完走</div><div class="v" id="passCard"></div><div class="s">7規模 × 10割当を計画</div></div><div class="metric"><div class="k">HD+FLD 4096 ranks</div><div class="v" id="largeCard"></div><div class="s">秒/step、現時点の5件中央値</div></div><div class="metric"><div class="k">4096 ranks 弱効率</div><div class="v" id="effCard"></div><div class="s">64-rank中央値を基準、暫定</div></div><div class="metric"><div class="k">HD+FLD 実行区間</div><div class="v" id="hourCard"></div><div class="s">完走＋未完走のnode-hours</div></div></div>

<section><div class="panel"><h2>1. Uniform weak scaling · 4系列</h2><p class="small">各rankに64³セルの1 MeshBlock。1 warm-up + 90 timed steps、dt=10⁻⁴。既存HD/MHD/MHD+FLDは各規模20独立割当の同一コホート。追加HD+FLDは別日の割当で各規模10件を目標とします。</p><div class="legend" id="legend"></div><div class="twocol"><div><h3>Complete timestep [秒/step]</h3><svg id="timeChart" class="chart" role="img" aria-label="弱スケーリングの完全ステップ時間と四分位範囲"></svg></div><div><h3>Throughput [百万cell更新/秒/rank]</h3><svg id="rateChart" class="chart" role="img" aria-label="rankあたりスループットと四分位範囲"></svg></div></div><p class="small">横軸はMPI rank数（対数目盛）。縦の棒は割当間のQ1–Q3。白抜き点は予定数に達していない暫定値です。グラフの点にカーソルを重ねると値が表示されます。</p><div class="scroll"><table class="data" id="weakTable"></table></div><div class="note">弱効率 = 同一系列の T(64 ranks) / T(N ranks)。throughput は各試行で 64³ / t を計算してから中央値を取っています。HD+FLD/旧HDなど別コホート間の倍率はallocation内の対応比ではありません。</div></div></section>

<section class="twocol"><div class="panel"><h2>2. 固定細分化メッシュの strong scaling</h2><p class="small">128³ root、5段固定細分化、2,752 leaf blocks、11,272,192 active cells。各規模5独立割当、1 warm-up + 10 timed steps。縦軸は全rankの最大完全ステップ時間。</p><svg id="strongChart" class="chart" role="img" aria-label="固定細分化メッシュのstrong scalingと四分位範囲"></svg><div class="scroll"><table class="data" id="strongTable"></table></div><p class="small">点線は1-node中央値からの理想的な1/N時間。計時には均一ガスの明示HD更新を含みます。動的AMR連成の結果ではありません。</p></div><div class="panel"><h2>3. 線形ソルバーとMG</h2><p class="small">周期Gaussian拡散、fine-grid Nx=128。最初の線形求解は1 rank・各5起動。相対許容値10⁻¹⁰。</p><div class="scroll"><table class="data" id="gaussianTable"></table></div><div class="note">8 ranks の全ステップ中央値：uniform FGMRES 0.045684秒、FGMRES+MG 0.029211秒。fixed AMR は0.067057秒と0.057954秒。いずれも各5起動、1 warm-up + 1 timed step。</div></div></section>

<section class="twocol"><div class="panel"><h2>4. 3D連成・restart長</h2><p class="small">8 ranks、各rankに64³セル。MG有無×restart 8/20/64、各5起動。FGMRES上限400、相対許容値10⁻⁸。</p><div class="scroll"><table class="data" id="practicalTable"></table></div><div class="note">MGありは15/15収束。MGなしは15/15で400反復に達し、許容値未達です。非収束を0秒や完走ステップとして扱っていません。</div></div><div class="panel"><h2>5. 数値確認・メモリの範囲</h2><ul><li>HD+FLDの1-rank出力付きpilotで密度・圧力・輻射エネルギーが正。4 step後の質量とガス＋輻射エネルギーの相対変化は8×10⁻¹⁴未満。</li><li>HD+FLD完走試行のNewton/FGMRESは収束。4096 ranksの現時点5件ではFLD solveが中央値1.0393秒/step、complete stepの約70.5%。真の線形残差の最大値は9.01×10⁻⁹。</li><li>SMR5の全20件は完走し、各stepでNewton 1回・FGMRES 12回。真の線形残差は最大3.23×10⁻¹¹。</li><li>既存弱スケーリングの全rank RSS走査はジョブ <code>1952661</code> が待機中。HD+FLDも全件完走後に走査予定。rank 0 のRSSから全rank最大値を推定しません。</li></ul><div class="note warn"><strong>未完走：</strong><span id="failText"></span>。失敗を性能標本には入れず、失敗記録と消費時間を保存しています。</div></div></section>

<section><div class="panel"><h2>残っている作業と再現元</h2><p>4096-rank HD+FLDの待機ジョブ：<code id="queued"></code>。これらが完走したら <code>reduce_new.py</code> で再集計し、<code>scan_hd_fld_allrank.pbs</code> で全rank計時・RSSを収集します。その後、<code>summarize_hd_fld.py</code> と <code>make_four_series_handoff.py</code> で確定CSVを作ります。</p><p class="small">固定source commit <code id="sourceCommit"></code>、src tree <code id="srcTree"></code>。HD+FLD専用入力 SHA-256 <code id="inputSha"></code>。入力は既存weak入力から磁場成分を0にし、非磁化HD+FLDを定義したものです。MHD+FLDとは物理条件が異なります。</p><p class="small">原資料：<code>/sqfs/work/K2513/u6c645/wor229_20261210/paper_port_20261224</code> のジョブ別raw logs、同ディレクトリの <code>README.md</code> と <code>paper_handoff_20261224.md</code>。ローカル再集計CSVはこのHTMLと同じディレクトリにあります。CPU仕様は<a href="https://www.hpc.cmc.osaka-u.ac.jp/wp-content/uploads/2026/04/SQUID_user_manual.pdf">SQUID公式利用手引き</a>を参照。既存のproduction source、solver default、論文TeX、採用図は変更していません。</p></div></section>
<p class="foot">図表は自給式HTMLとして生成しています。外部JavaScriptやネット接続は不要です。中央値とinclusive Q1–Q3を使用。node-hoursは記録されたアプリ開始・終了時刻による値で、ジョブのステージング等の課金時間を含みません。4096-rank HD+FLDは未確定のため、確定後に再生成してください。</p>
</main>
<script>window.addEventListener('error',e=>document.body.dataset.jsError=`${e.message} @${e.lineno}:${e.colno}`);</script>
<script id="dashboard-data" type="application/json">__DATA_JSON__</script>
<script>
const D=JSON.parse(document.getElementById('dashboard-data').textContent);
const colors={hd:'#177e89',mhd:'#5157a5',hd_fld:'#d47b20',mhd_fld:'#aa3b65'};
const labels={hd:'HD',mhd:'MHD',hd_fld:'HD+FLD',mhd_fld:'MHD+FLD'};
const fmt=(x,d=3)=>Number(x).toFixed(d);
function setText(id,value){document.getElementById(id).textContent=value}
setText('asof','集計 '+D.snapshot.generated);setText('passCard',D.snapshot.hd_pass+'/70');
const largest=D.weak.find(x=>x.variant==='hd_fld'&&x.nodes===64);
setText('largeCard',fmt(largest.median,3));setText('effCard',fmt(largest.efficiency*100,1)+'%');
setText('hourCard',fmt(D.snapshot.pass_hours+D.snapshot.fail_hours,1));
setText('failText',D.snapshot.failure);setText('queued',D.snapshot.queued_4096.join(' / '));
setText('sourceCommit',D.snapshot.source_commit);setText('srcTree',D.snapshot.src_tree);setText('inputSha',D.snapshot.hd_input_sha256);

function table(id,heads,rows){const t=document.getElementById(id);const thead=document.createElement('thead'),tr=document.createElement('tr');for(const h of heads){const th=document.createElement('th');th.textContent=h;tr.appendChild(th)}thead.appendChild(tr);t.appendChild(thead);const body=document.createElement('tbody');for(const row of rows){const r=document.createElement('tr');if(row.partial)r.className='partial';for(const value of row.values){const td=document.createElement('td');td.textContent=value;r.appendChild(td)}body.appendChild(r)}t.appendChild(body)}
table('weakTable',['MPI ranks','HD 秒','MHD 秒','HD+FLD 秒 [件数]','MHD+FLD 秒','HD+FLD throughput M/rank','HD+FLD total G/s','HD+FLD 弱効率'],[1,2,4,8,16,32,64].map(n=>{const g=Object.fromEntries(D.weak.filter(x=>x.nodes===n).map(x=>[x.variant,x]));return{partial:g.hd_fld.provisional,values:[64*n,fmt(g.hd.median,4),fmt(g.mhd.median,4),fmt(g.hd_fld.median,4)+' ['+g.hd_fld.n+'/10'+(g.hd_fld.provisional?' 暫定':'')+']',fmt(g.mhd_fld.median,4),fmt(g.hd_fld.rate,4),fmt(g.hd_fld.rate*g.hd_fld.ranks/1000,3),fmt(g.hd_fld.efficiency*100,1)+'%']}}));
table('strongTable',['nodes','ranks','blocks/rank','中央値 秒','Q1–Q3 秒','speedup','効率','RSS MiB/rank†'],D.strong.map(x=>({values:[x.nodes,x.ranks,x.blocks,fmt(x.median,4),fmt(x.q1,4)+'–'+fmt(x.q3,4),fmt(x.speedup,2),fmt(x.efficiency*100,1)+'%',fmt(x.rss_mib,0)]})));
const st=document.getElementById('strongTable');const cap=document.createElement('caption');cap.textContent='† 各runの全rank peak RSS最大を取り、5 runの中央値';cap.style.cssText='caption-side:bottom;text-align:left;color:#5c6d7c;font-size:.74rem;padding-top:8px';st.appendChild(cap);
const methodName={fgmres_none:'FGMRES',fgmres_mg:'FGMRES+MG',diagnostic_mg:'診断MG'};
table('gaussianTable',['mesh','方法','中央値 秒','Q1–Q3 秒','K','q','最大真残差'],D.gaussian.filter(x=>x.series==='first_solve').sort((a,b)=>a.mesh.localeCompare(b.mesh)||a.method.localeCompare(b.method)).map(x=>({values:[x.mesh,methodName[x.method],fmt(x.median,6),fmt(x.q1,6)+'–'+fmt(x.q3,6),fmt(x.iterations,0),fmt(x.q,3),x.residual.toExponential(2)]})));
table('practicalTable',['方法','restart','完走/試行','中央値 秒/step','400回上限'],D.practical.sort((a,b)=>a.method.localeCompare(b.method)||a.restart-b.restart).map(x=>({values:[methodName[x.method],x.restart,x.completed+'/'+x.attempted,x.median===null?'—':fmt(x.median,4),x.cap]})));

const ns='http://www.w3.org/2000/svg';
function el(tag,attrs={},parent){const x=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))x.setAttribute(k,v);if(parent)parent.appendChild(x);return x}
function label(parent,x,y,s,attr={}){const t=el('text',{x,y,...attr},parent);t.textContent=s;return t}
function draw(svgId,groups,opts){const svg=document.getElementById(svgId),W=900,H=330,m={l:74,r:25,t:22,b:56},ww=W-m.l-m.r,hh=H-m.t-m.b;svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
 const xMap=v=>m.l+(Math.log2(v)-Math.log2(opts.xMin))/(Math.log2(opts.xMax)-Math.log2(opts.xMin))*ww;
 const yMap=v=>m.t+(opts.logY?(Math.log(v)-Math.log(opts.yMin))/(Math.log(opts.yMax)-Math.log(opts.yMin)):(v-opts.yMin)/(opts.yMax-opts.yMin))*hh;
 const yp=v=>m.t+hh-(yMap(v)-m.t);
 for(const tick of opts.yTicks){const y=yp(tick);el('line',{x1:m.l,x2:W-m.r,y1:y,y2:y,class:'grid'},svg);label(svg,m.l-9,y+4,opts.yFormat(tick),{class:'axis','text-anchor':'end'})}
 for(const tick of opts.xTicks){const x=xMap(tick);el('line',{x1:x,x2:x,y1:m.t,y2:m.t+hh,class:'grid'},svg);label(svg,x,H-29,String(tick),{class:'axis','text-anchor':'middle'})}
 el('line',{x1:m.l,x2:W-m.r,y1:m.t+hh,y2:m.t+hh,class:'axisline'},svg);el('line',{x1:m.l,x2:m.l,y1:m.t,y2:m.t+hh,class:'axisline'},svg);label(svg,m.l+ww/2,H-5,opts.xTitle,{class:'axis','text-anchor':'middle'});
 if(opts.ideal){const y0=yp(opts.ideal.median),y1=yp(opts.ideal.median/opts.xMax);el('line',{x1:xMap(opts.xMin),x2:xMap(opts.xMax),y1:y0,y2:y1,class:'ideal'},svg);label(svg,W-m.r-5,y1-7,'理想 1/N',{class:'axis','text-anchor':'end'})}
 for(const [key,points] of Object.entries(groups)){const g=el('g',{'data-series-group':key},svg),color=colors[key]||'#176a88';const p=points.slice().sort((a,b)=>a[opts.xKey]-b[opts.xKey]);el('polyline',{points:p.map(q=>`${xMap(q[opts.xKey])},${yp(q[opts.medKey])}`).join(' '),stroke:color,class:'seriesline'},g);
  for(const q of p){const x=xMap(q[opts.xKey]),med=yp(q[opts.medKey]),lo=yp(q[opts.q1Key]),hi=yp(q[opts.q3Key]);el('line',{x1:x,x2:x,y1:lo,y2:hi,stroke:color,class:'whisker'},g);el('line',{x1:x-6,x2:x+6,y1:lo,y2:lo,stroke:color,class:'whisker'},g);el('line',{x1:x-6,x2:x+6,y1:hi,y2:hi,stroke:color,class:'whisker'},g);const c=el('circle',{cx:x,cy:med,r:5.2,fill:q.provisional?'white':color,stroke:color,class:'dot'},g);const title=el('title',{},c);title.textContent=`${q.label||key} ${q[opts.xKey]} ${opts.xTitle} n=${q.n}\n中央値 ${fmt(q[opts.medKey],6)}\nQ1–Q3 ${fmt(q[opts.q1Key],6)}–${fmt(q[opts.q3Key],6)}${q.provisional?'\n暫定':''}`}
 }
}
const series=['hd','mhd','hd_fld','mhd_fld'];const grouped=Object.fromEntries(series.map(k=>[k,D.weak.filter(x=>x.variant===k)]));
draw('timeChart',grouped,{xKey:'ranks',medKey:'median',q1Key:'q1',q3Key:'q3',xMin:64,xMax:4096,xTicks:[64,128,256,512,1024,2048,4096],xTitle:'MPI ranks',yMin:.1,yMax:2.5,yTicks:[.1,.2,.5,1,2],yFormat:x=>String(x),logY:true});
draw('rateChart',grouped,{xKey:'ranks',medKey:'rate',q1Key:'rq1',q3Key:'rq3',xMin:64,xMax:4096,xTicks:[64,128,256,512,1024,2048,4096],xTitle:'MPI ranks',yMin:.1,yMax:2.5,yTicks:[.1,.2,.5,1,2],yFormat:x=>String(x),logY:true});
draw('strongChart',{strong:D.strong.map(x=>({...x,label:'固定SMR5',provisional:false}))},{xKey:'nodes',medKey:'median',q1Key:'q1',q3Key:'q3',xMin:1,xMax:8,xTicks:[1,2,4,8],xTitle:'nodes',yMin:0,yMax:5.5,yTicks:[0,1,2,3,4,5],yFormat:x=>String(x),logY:false,ideal:{median:D.strong[0].median}});
const legend=document.getElementById('legend');for(const k of series){const row=document.createElement('label');const box=document.createElement('input');box.type='checkbox';box.checked=true;box.addEventListener('change',()=>document.querySelectorAll(`[data-series-group="${k}"]`).forEach(g=>g.style.display=box.checked?'':'none'));const sw=document.createElement('span');sw.className='swatch';sw.style.background=colors[k];row.append(box,sw,document.createTextNode(labels[k]));legend.appendChild(row)}
</script>
</body></html>'''


def main():
    data = json.dumps(make_data(), ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    OUT.write_text(HTML.replace('__DATA_JSON__', data), encoding='utf-8')
    print(OUT)


if __name__ == '__main__':
    main()
