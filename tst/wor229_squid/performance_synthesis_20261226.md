# SQUID性能評価の統合整理（2026-12-26）

対象は論文用固定Athena++ `54494e9ee31c8abf87e2a7b9429748516383dd5d`
（`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`）。
原稿、採用図、production solver/defaultはこの整理では変更していない。
以下の数値は各成果物の完了済みreceiptに基づく。SQUIDの待機ジョブの
現在状態を主張する資料ではない。

## 1. Athena++単体：論文へ渡せる測定

SQUID CPU、64 MPI ranks/node、1 rankに64³セルの1 MeshBlock、
1 warm-up+90 timed steps、固定`dt=1e-4`。HD/MHD/MHD+FLDを
同一allocationでセット測定し、1/2/4/8/16/32/64 nodeの各規模に
20完走allocation、計420有効run。2件の時間切れは別に保存し、
有効な遅い値も残した。rank 0のcomplete-step壁時計の中央値を使う。
別日に測ったMHD単独追加runは混ぜない。

| ノード | HD [s/step] | MHD [s/step] | MHD+FLD [s/step] | MHD+FLD/MHD | MHD+FLD弱効率 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.136826 | 0.292479 | 1.614422 | 5.520 | 100% |
| 8 | 0.137445 | 0.295021 | 1.680213 | 5.695 | 96.1% |
| 64 | 0.137976 | 0.297582 | 1.722481 | 5.788 | 93.7% |

HD+FLDも同じrank/cell条件で1–64 nodeを各10完走allocation測定済み。
1 nodeで1.365957、64 nodeで1.480739 s/step、64 node弱効率は92.2%。
64 nodeの`fld_solve`中央値は1.040189 s/step。HD+FLDと旧HDは
別allocation・別日の系列なので、その中央値比は対応試行ではない。
全rankのpeak RSSとstep時間差は別途確認済み。

固定階層のstrong scalingは1/2/4/8 node、各5 allocationで完走。
128³ root、固定細分化5段、11,272,192 active cellsの同じ階層で、
1 node 4.922707から8 node 0.634083 s/step、speedup 7.764、
効率97.0%。これは固定階層の拡散試験で、動的AMR連成の性能値ではない。
1-rank Gaussianの線形求解と8-rank coupledのFGMRES/MG比較も
SQUID版へ移植済み。8-rank coupledではFGMRES+MGが15/15完走、
MGなしは共通400反復上限に15/15到達し、未収束時間を速度比にしていない。

数値と測定条件、CSV、再生成手順は
[`paper_handoff_trio64_20261213.md`](paper_handoff_trio64_20261213.md)と
[`paper_port_20261224/paper_handoff_20261224.md`](paper_port_20261224/paper_handoff_20261224.md)。
本文・採用図の更新は論文担当が同一系列として行う。

## 2. 他コードと公正に比較できる範囲

同じSQUID CPU、64 ranks/node、各rank 64³ active cells、周期3D sineの
密度・圧力初期場、単位、領域、境界、時間刻みと測定窓を近づけた。
各コードの自然なblock/grid分割と標準的なsolver設定を尊重し、
計時範囲・最終物理時刻・数値場を別々に検証した。コード間の
**weak efficiency**はコード内の`T(1)/T(N)`として読めるが、
絶対秒数の順位にはsolver、コンパイラ、timer定義と精度差が残る。

PLUTOは公開ソースでHDのみ実測。HLLC、RK2で1–64 node、
固定64³局所分割の各規模10 run/5 allocationがある。この系列の
1/64 node中央値は0.398864/0.449310 s/step、64 node弱効率88.8%。
同じcell数のAthena++ HDは0.136826/0.137976 s/step、64 node弱効率99.2%。
PLUTOの自動分割との同一allocation交互試験は一部規模で実施したが、
分割の最終選択は完了資料にない。したがって固定分割系列の数字を
「PLUTOの最適配置」とは呼ばない。4 nodeのPLUTO中央値は
0.449485 s/stepで8 nodeより遅く、有効値として残す。

1 nodeの同一allocation A/B/B/Aによるコード**内**の構成倍率は、
Athena++ HD+FLD/HD 10.03 [10.00,10.08]、MPI-AMRVAC 11.67
[11.67,11.67]、CASTRO 3.86 [3.86,3.89]（各5 allocation）。
RAMSESはFLD有効ビルドがMHDであるため、**MHD+FLD/MHD**
1.13 [1.13,1.14]を別系列として測った。これらはFLD solver単独の
費用でも、コード間のFLD速度比でもない。

Athena++、RAMSES、MPI-AMRVAC、CASTROのLTE sine初期場は
1 nodeの全16,777,216セルで照合した。しかし2 step後の輻射
エネルギーは一致しなかった。`t=0.0002`のEr範囲はAthena++
0.6599354–0.6599363、RAMSES 0.5878513–0.7454236、
MPI-AMRVAC 0.6029937–0.7266534、CASTRO 0.5874562–0.7463896。
そのため、他FLDコードの多ノード統計比較を止めた。
1 nodeの計時試行は診断値として保管し、**FLD速度順位には使わない**。

PLUTOのFLD実装は入手できず、SQUIDでのPLUTO FLD実測はない。
Kolbらの別の円盤strong-scaling問題の「HDが総時間の40–50%」から
得る2–2.5倍を、今回の簡単なHD weak-scaling時間に掛けて
PLUTO FLDの仮想点を作らない。文献の値は適用範囲とともに文章で示す。

統合HTMLと再生成手順は
[`crosscode_overview_20261225/index.html`](crosscode_overview_20261225/index.html)、
対応構成倍率の全試行は[`hd_fld_ratio_20261225/RESULTS.md`](hd_fld_ratio_20261225/RESULTS.md)、
FLD場の検証は[`crosscode_matched_weak_20261225/README.md`](crosscode_matched_weak_20261225/README.md)。
統合HTMLは12/25時点の暫定表示であり、PLUTO分割選択中の表記を残す。

## 3. Athena++のFLD費用の解釈

WOR-236の同一allocation MHD/MHD+FLD対応測定では、
`T(MHD+FLD)=1.656510=0.291914(MHD)+1.021191(fld_solve)
+0.280107(陽的更新増分)+0.063298(その他増分)` s/step。
倍率5.675と内訳が閉じる。追加時間1.364596 s/stepの約74.8%は
`fld_solve`、約20.5%は陽的更新増分。MHD+FLD−MHD全体を
陰解法の時間と呼ばない。
この対応測定のMHD+FLD値は既存20割当系列の1-node中央値より約3%遅く、
測定時期・allocationの違いとして扱う。

計測専用バイナリによる1 node、64 rank、30 timed step×2回では、
`fld_solve`の中央値1.02104 s/stepの内訳はMG前処理0.53195
（52.1%）、Newtonの線形driver外0.21160（20.7%）、Schur作用素
0.08080（7.9%）、FGMRESの明示的な全体reduction0.06225（6.1%、
rank 0）、残り0.13445（13.2%）。MG前処理は約6回/step。
MG・作用素の時間にもMPI通信と待機を含み、reductionの行は
MPI総時間ではない。元版と計測版の31 solveの反復数・真残差は一致した。

線形許容値1e-8のAと1e-4のCを同一allocationで比較すると、
full stepの中央値は1.66588から1.42675 s/stepへ約14%短縮。
この滑らかな固定問題では最終場の相対L2差はrho 2.04e-13、
pressure 2.57e-11、Er 4.03e-12で、保存性も確認した。
ただし一般の物理問題で1e-4をproduction defaultに採用できる
証拠ではない。dt=1e-4のJacobi系は200反復上限で未収束だった。
低拡散数ではJacobiが僅かに有利な領域もあり、MG優位は
問題の拡散数と反復数に依存する。Flockらの円盤問題での
輻射module 22.5%という割合とは物理・解法・収束条件が違う。

WOR-236の[詳細](https://github.com/mizutani09/athena/blob/codex/wor236-squid-cost-20261225/tst/wor236_squid/REPORT.md)
と[費用分解HTMLのソース](https://github.com/mizutani09/athena/blob/codex/wor236-squid-cost-20261225/tst/wor236_squid/results/cost_breakdown.html)を参照。
ブラウザ表示用HTMLはローカルworktreeの同じパスにある。

## 4. 論文向けの結論と残作業

- Athena++単体：1–64 nodeのSQUID weak scaling、HD+FLD、固定階層strong
  scaling、線形solver表とMG比較は、条件・試行数・数値診断を添えて
  論文担当へ渡せる。別物理系列・別rank配置のXD値と混在させない。
- 他コードHD：PLUTOの実測weak scalingは補助比較になるが、分割の
  採用判定とtimer差の注記を最終化する。単純な絶対速度順位は主張しない。
- 他コードFLD：まず1 node・2 stepのEr差の原因（輸送/熱結合の設定、
  単位・係数、時間刻みとtimer範囲）を小規模で解決する。
  場と最終時刻が揃ってから多ノード統計測定へ進む。
- PLUTO FLD：実装・実測値がないため同一グラフへの推定点は置かない。
- WOR-236：1e-4許容値とMG費用の結果は固定試験の感度・要因分析
  として掲載可能。default変更や一般的速度優位の結論には使わない。
