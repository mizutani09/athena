# WOR-216/232: guarded界面の統合候補（2026-12-17）

## 提案する変更

固定publication source `54494e9ee31c8abf87e2a7b9429748516383dd5d`（src tree `62db17d416cd7f2e733b134d95f939a7c33746cf`）から派生したguarded opt-in候補 `d8d3195f7b573b0330d1f5c4acc7c58ad74955d9` を基準とする。このbranchは次の二点だけを追加する。

1. `SyncInterfaceFaceMoments()` の状態momentを、使われる6境界面だけで形成する。8³ MeshBlockでは形成対象を3072組から384組に減らす。補間式、common-face flux、正値guard、Jv、既定の物理経路は変更しない。実験的`CenteredFaceTrial`の全cell経路は維持する。補正moment形成・受信走査の追加削減は2ノード各3組で一貫した利点がなく、このbranchに入れない。
2. `ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1` を明示した場合だけ、入力に`post_schur_smooth`がないときの既定値を0にする。guard無効時の多階層既定値16と、入力で明示された値は保持する。guard環境変数を要求したうえで非零値を明示した場合は警告する。FLD modeの初期化前にdriver constructorが呼ばれるため、この判定には構成済みpredicateではなく明示的な環境変数を使う。guardがretryで後から無効になっても、そのsolveではpost=0を維持する。

Production/default経路、論文TeX、publication sourceには統合していない。guarded modeを全計算の既定値へ切り替える提案でもない。

## なぜguard付きだけpost=0か

`post_schur_smooth`はFGMRESのMG-V-cycle内の`npostsmooth`とは異なる。FGMRES終了後、補正をMeshBlockへ戻した後の7点Jacobi掃引である。guarded quadraticの粗細界面Jvは非局所face momentを含むが、このJacobiは7点係数と通常の境界交換を使う。実験診断版で`AthenaSchurLinearSystem::Apply()`による**実際の作用素**の残差を測った。

| 32-rank 1-step | FGMRES後 | post=16後 | 判定 |
|---|---:|---:|---|
| guard無効 | `4.4309e-12` | `1.8977e-16` | 改善 |
| guard有効 | `4.9167e-11` | `3.7947e-7` | 約7718倍悪化 |

同じ5ノード560-rank・各3組・60 steps・5 warm-up+55計測では、guard有効/無効のFLD時間比は`post=16`のwideで中央値`3.289`、sharpで`0.729`。wideのNewton/FGMRESは無効`60/240`、有効`180/1020`。この結果は性能上も非整合post smootherを放置できないことを示す。診断計測は追加matvecを行うため性能測定には含めない。CSV・解析script・rawは兄弟directoryの`wor216_jv_multinode_20261216`と、D driveの`/mnt/d/output/simulation/wor216_multinode_20261216/post_true_diag.tar.zst`。

追加の真の残差診断（job `366405` guardあり、`366406` guardなし）では、後段Jacobiを**1回だけ**適用した時点でguardありの相対残差が`4.917e-11→3.782e-7`へ悪化した。2/4/8/16回でも約`3.795e-7`。guardなしでは0/1/2/4/8/16回で`4.431e-12→2.977e-14→5.636e-16→1.898e-16→1.898e-16→1.898e-16`と改善した。従って「FGMRESだから後段平滑化が一般に不要」という結論ではない。guarded作用素に対する現行7点後段平滑化だけが不整合である。図と全値はD drive `report/figure_post_sweep_true.pdf` と `report/results_post_sweep_true.csv`。

診断版のguard有効・1-step HDFは、別のhandoff診断版の全3保存時刻と`post=0/16`の両方でbitwise一致した。追加matvecによって今回の数値解が変わっていないことを確認した。計測instrumentationは独立branch `codex/wor216-post-smoothing-diagnostic-20261217`、commit `5e8296a38e536bfa0c5b740111a93d874e3647d2` に保存し、正式候補には含めていない。

## 精度・安全性の証拠

- guarded補間の先行試験では、可変opacity 10倍・中央SMR cubeのEr L1が、同じuniform参照解に対して`1.03684e-9`から`6.67034e-10`へ35.7%低下。sharp Gaussian 32配置では無guard二次補間が31配置で負ghostを作り失敗、guard付きは32/32完走した。これらは特定問題の値であり一般的な精度保証ではない。
- 状態moment形成だけの変更は、32/112-rank Jv診断の全global行、coupledの13保存時刻・sharpの2保存時刻の全HDF datasetが元のguard候補とbitwise一致。2ノード224-rank各3組では元のguard候補に対するFLD時間比の中央値がwide`0.638`、sharp`0.593`。5ノードの**Jv gate側**同等変更ではgate版に対するFLD時間比がwide`0.715`、sharp`0.692`。guard側の5ノード直接差を別系列の値から推定しない。
- candidateの通常MG設定では、static/adaptive 12-step直接計算と4-step restartの共通3保存時刻が、それぞれ全HDF datasetでbitwise一致（候補そのもののXD job`366352`）。
- guard有効で入力からpostを省略した版と明示`post=0`版、guard無効で省略した版と明示`post=16`版は、各32-rank・12-stepの4保存時刻でbitwise一致。job`366342`、通常最適化binary SHA256`1a4b73d42fef53a2d80363966b18d8925986f1ff0a4f4d6e5d57ac854571fd88`。guard有効では実際のログがpost=0、無効では16を示す。
- GNU系OpenMP build（`mpicxx -O3 -fopenmp`）で32 ranks×1 threadと32 ranks×2 threadsの各12-stepが収束し、4保存時刻が全HDF datasetでbitwise一致（候補そのもののjob`366355`、binary SHA256`ed34c7c35d1b67315a3aa691ee7ff1b143b9b70fffbbef60583d629ffd768829`）。一方、新しく作ったIntel `mpiicpx -ipo -xhost -qopenmp` buildの12-stepは1 threadでもNewton backtrackingに失敗した。元のguard候補を同一Intel条件で比較していないため、face変更に帰属しない。通常GNU系buildとは区別して記録する。

## ソース監査と残る判断

`interface_moments_` の物理的な読み出しは、coarse/fineおよびsame-levelのface-adjacent first ghostと、face上のactive cellに限られる。汎用`LoadBoundaryBufferToCoarser()`は内部cellもrestrictionするが、face接続の共通face layerは実際のfine-face momentで上書きされる。edge/cornerの現在の複合face作用素では数値回帰が通る。ただし将来、edge/cornerで内部momentを直接使う新経路を追加する場合はこの局所化を再監査する。

新候補の物理的な採用判断には、guardを有効にする対象applicationの精度・保存性・費用を別途確認する。5ノード中間post値screen job `366295`（guardなし）・`366319`（guardあり）は両方完了した。各値1回の**異なるbinaryによるscreen**であり、時間比を統計的に比較しない。guardありwideではpost=1/2/4/8のどれもNewton 180回/60 stepsとなり、guardなしwideではいずれも120回だった。今回の32-rank真の残差診断と併せると、guardありの後段平滑化を現行7点Jacobiで復活させる根拠はない。

統合候補そのものの5ノード直接本測定（job `366397` wide、`366398` sharp）は、同一binary SHA256 `1a4b73d42fef53a2d80363966b18d8925986f1ff0a4f4d6e5d57ac854571fd88`、560 ranks、60 steps、各3組の交互測定で全run正常収束した。guardなしは未指定post=16、guardありは未指定post=0。55-step FLD時間のguardあり/なしpaired比中央値はwide **`2.345`**（`2.298–2.433`）、sharp **`0.502`**（`0.489–0.525`）。Newton/FGMRES合計はwide `60/240→120/725`、sharp `240/1140→120/600`。真の線形残差は全runで`1e-10`以下、stagnation/accepted backward retryは0。wideでは反復増加により遅く、sharpでは反復減が支配して速い。これはguarded補間・厳密Jv・異なる安全なpost既定値の**複合効果**で、全applicationでの高速化を意味しない。図・CSVはD drive `report/figure_guard_ready5.pdf`、`report/results_post_sweep_ready5.csv`。guardをopt-inのままにする判断は妥当である。

既存draft PR #18（guard補間）を基底とし、このbranchをその上の**別draft PR #21**でレビューする。publication固定版のJvを修正するdraft PR #19と、その交換をgateするdraft PR #20は別系列である。`git merge-tree --write-tree origin/pr20-head origin/codex/wor216-guard-ready-20261217` の乾式統合では、`src/bvals/bvals_refine.cpp`、`src/linear_solver/schur_athena_system.cpp`、`src/nr_multigrid/NRFLD.cpp`、`src/nr_multigrid/NRFLD_jacobian_diagnostic.cpp`、`src/utils/nrfld_face_reconstruction.hpp` の5ファイルで内容競合した。**自動統合可能とは判断していない。** PR #19/#20のdefault Jv経路とguarded Jv経路を、同じresidual/operator/diagnosticに重複適用しないよう、専用統合branchで解決し、coarse/fine有限差分Jv、各物理回帰、restart/OpenMP、5ノード性能を再確認する必要がある。PRのmerge、guardの既定化、production solverへの統合は著者判断とする。

## 再現場所

このbranchの`xd_guard_ready_restart.sbatch`、`xd_guard_ready_omp.sbatch`、`xd_guard_ready_config_gate_v2.sbatch`が追加回帰の実行script。全入力・全rankログ・Slurm record・HDF・hashはXD `/work/mizutaniks/wor216_multinode_20261216/`、D drive `/mnt/d/output/simulation/wor216_multinode_20261216/`。face性能・Jv診断の解析scriptとCSVは`wor216_jv_multinode_20261216/`、元のguard候補の精度・保存性は`wor216_guard_release_20261215/REPORT_JA.md`を参照。

通常設定5ノードの元データ4系列はD drive `default5_guard_default5_raw.tar.zst` にアーカイブし、全33,868 entryを読み切って検査した（SHA256 `4be710fbd3e2580f2b6271dfdef2faa1199c74ea348268a611525886225d880e`）。

追加のpost sweep、候補pilot/本測定、真の残差診断の元データはD drive `post_sweep_guard_ready_raw.tar.zst` にアーカイブし、全34,263 entryを読み切って検査した（SHA256 `5fee4c5835b968035e6892b75c67d7fc8928e673db806b08e2bebd4be0475daf`）。

## WOR-231 c19885 実collapse gate（2026-12-17追記）

WOR-231の保存的MHD remap基盤に本候補の2 source変更を隔離移植した同一binary（SHA256 `debfd188cf95e8bb067e245daec5c3b425a26827adb9c488ce38347fb206ab97`）で、同じc19885 checkpoint・5 XD nodes/320 ranksを比較した。checkpointには旧名の`nrfld/post_mg_smooth=16`が**保存されており**、guard時の新しいdefault=0は再開時には適用されない。job `366649`はpost=16のまま最初のNewtonで18反復後にstagnation（final normalized max `5.2744e-4`）、受理step 0。保存済みキーをコマンドラインから`nrfld/post_mg_smooth=0`に変更したjob `366701/366702/366772/366773`は同じバイナリでc19885→20085の**200 stepを受理**した。100-step各区間でNewton 300反復・FGMRES 3070/3107反復、最大最終非線形残差 `4.845e-6`/`1.464e-6`（許容`1e-5`）、最大true linear relative residual `9.929e-7`/`9.976e-7`（目標`1e-6`）。full-solve fallback、opacity異常、fatalはいずれも0。最終restartのcycle 19985/20085を実ファイルから確認した。

既存のtwo-point fallback系列とcycle 20085を比較すると、guard側の`rho_max`は約0.061%低く、`Tgas_max`は約0.014%低い。物理時刻は完全には一致しないので同cycle比較は精度優劣の証明にならない。詳細・解析script・CSV・HTML・実行script・source manifestは`guard_collapse_gate/`、raw小容量データはD drive `/mnt/d/output/simulation/wor216_guard_collapse_gate_20261217/`、大容量restart/HDFはXDのWOR-231 opacity gateに保存した。

統合時には、**既存restartの旧名`post_mg_smooth`保存値を確認する手順**が必要。既定値変更だけでは保存値を上書きしない。明示的なpost>0に警告を出す現候補の動作は維持する。200-stepの収束は重要なapplication gateの通過だが、長期collapseの物理解、全エネルギー収支、別checkpointの頑健性、PR #19/#20との最終統合回帰は引き続き確認する。
