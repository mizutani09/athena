# WOR-216/232：界面Jvとguarded補間の物理・5ノード性能評価

2026-12-17。publication固定sourceは `54494e9ee31c8abf87e2a7b9429748516383dd5d`（`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`）。今回の計算は独立した実験branchを使い、publication solver、既定値、論文TeXは変更していない。

## 二つの変更を分けて考える

1. **正確なJv**：固定版の正値制限付き接線補間では、状態に依存する縮小率 `θ` の微分が線形作用素から欠けていた。`δ(θT)=θδT+Tδθ` としてSchur作用素と非線形残差の方向微分を揃える。非線形の物理flux自体は変更しない。無条件版 `004a1d5d5` と、制限が不活発な場合に追加moment交換を省略するgate版 `ad9dc4492` は別のdraft PR #19/#20。
2. **Guarded normal quadratic**：粗側接線補間と法線二次補間を、局所正値性を確認して使用する別のopt-in候補。branch `codex/wor216-guard-release-candidate-20261215`。これは物理残差の離散化を変更するため、解の精度・頑健性・計算時間を別々に評価する。Jvだけの5ノード比較と混同しない。

## 既存の物理回帰・精度証拠

Jv修正の直接診断では、sharp 3D SMRのcoarse/fine faceにおけるfrozen-coefficient global Jv相対L2が `5.3393e-7` から `1.5919e-12`（smooth方向、差分幅 `1e-4`）へ、Newton方向では `1.1559e-4` から `3.7406e-11` へ減った。sharp放射のみ、adaptive gas–radiation結合、3D cosineを各12 stepで比較したところ、全runが収束し、放射エネルギー、質量、gas+Erエネルギー保存、正値性を維持した。sharp放射のみの現行版とgateの全保存時刻のEr相対L1差は `1.877e-16`、最大差 `4.963e-15`。adaptive coupledの圧力最大差は `1.78e-15`、速度最大差は `4.24e-21`。したがって確認した条件での利点は物理解の変更ではなく、線形化の整合と収束回数の減少である。詳細は `tst/nrfld_validation/wor216_jv_gate_20261216/REPORT_JA.md` とそのraw。

Guarded normal quadraticは、既存のcentral cube・可変opacity 10×・12-step問題で、同じuniform N256数値参照解に対するErのL1を `1.03684e-9` から `6.67034e-10`（35.7%減）にした。保存性、正値性、restart/regrid、2-thread OpenMP、短いcollapse checkpointの回帰は先行報告にある。候補commitは `d8d3195f7b573b0330d1f5c4acc7c58ad74955d9`、`src` tree `318c88953818135e9863705b16078d53408344b4`、XDのflag-cache付きbinary SHA256は `6869bdba4ea86e214eb941b12e2bb2ad970b9a5acc53214c89177a776f0e71f8`。ただし別の滑らかな条件では大域誤差の95.9%が非細分化領域にあり、補間の高次化よりrefinement配置の方が効いた。これらは独立した問題の結果で、すべてのFLD問題で35.7%改善するという意味ではない。

先行のsharp Gaussian 32配置では無条件二次補間が31/32で負のEr ghostを生じ失敗し、guard付きは32/32完走した。よってguardを取り除いて高速化する案は物理的頑健性を損なう。guardの導入は誤差・正値性のための選択であり、今回の高速化ではguardの判定式やfallbackを変えない。

## 5ノードの測定方法

XD2000 `M-test-a`、5専有ノード、560 MPI ranks（112/node）、2 CPU/rank、`OMP_NUM_THREADS=1`、Intel oneAPI MPI、通常最適化build。3D周期、root `128³`、中央 `[0.25,0.75]³` に固定SMR一段、MeshBlock `8³`、正値制限付き接線補間有効。radiation-only・可変flux limiter、可変opacity（密度比10）、固定 `dt=2.5e-8`、60 steps、最初の5 stepsをwarm-upとして除外。出力は計測区間で発生しない。Newton/FGMRES threshold `1e-10`。`post_schur_smooth=0` は先行WOR-216探索と揃えた**実験診断設定**であり、publication既定値の性能値ではない。その他MG設定は入力の通り。wideはGaussian幅0.06、sharpは0.02。それぞれbase、無条件厳密Jv、gateを同一入力・同一配置で3回ずつ交互に測定した。全560 rankのtimer JSONを検査し、各rankの55-step計測時間の**最大値**をcritical pathに採用した。全runの60回のNewton solveは収束し、stagnation/accepted backward retryはゼロ。Slurm job `366092`（pilot）、`366098`（sharp）、`366099`（wide）。

### Jv候補の実測

各値は55-stepのFLD solver critical-path時間。括弧は3回の範囲。比は同じrepeatの対比の中央値で、3点の範囲を付す。別々のrunの中央値を割った値ではない。

| 条件 | base時間 [s] | 無条件Jv/base | gate/base | Newton/FGMRES（60 steps） |
|---|---:|---:|---:|---:|
| wide | 32.03 (31.99–32.79) | 1.091 (1.085–1.139) | 1.025 (0.995–1.146) | 全版120/840 |
| sharp | 50.16 (49.64–51.77) | 0.600 (0.573–0.603) | 0.595 (0.577–0.610) | base 240/1191、Jv/gate 120/621 |

sharpのwall critical-path比は無条件Jv/base `0.609`、gate/base `0.604`。wideのwall比はそれぞれ `1.087`、`1.024`。wide gateの3回目はFLD比 `1.146` で収束異常はなく、有効値として残した。このrunは560 rankすべてが同程度に遅く、rank時間の中央値 `36.628 s`、最大 `36.717 s` だった。局所rankの遅延やload imbalanceでは説明できないが、ノード全体の遅延原因は未確定。3回では真の平均overheadは確定できない。5ノードでのgateはwide時もglobal `MPI_Allreduce` を毎Newton状態で行うが、active limiterがなければ追加moment交換を省く。無条件Jvはwideで約9%遅い。sharpではJv整合性の改善による反復削減が通信費を上回った。

5ノード試験の入力は放射のみの局所的な合成問題であり、gas–radiation結合applicationやuniform weak scalingの性能値として外挿しない。2ノードと5ノードはroot格子数が異なるため、両者の絶対秒数からstrong/weak scaling efficiencyを計算しない。今回の5ノード試験では、run終端のHDFを保存していないため、最終物理場の比較は上記の12-step独立回帰に依拠する。

## 通常の多階層MG設定での5ノード再測定

上の探索系列は `post_schur_smooth=0` だった。通常の多階層MG既定値は `16` なので、同じ物理入力、560 ranks、60 steps（5 warm-up+55計測）、wide/sharp各3組、base/gate/faceを交互に測った。各runの560 rankのtimerを確認した。job `366121`/`366122` は1-step pilot、`366260`/`366261` は本測定で、すべて正常終了した。全runでNewton/FGMRESは収束し、stagnationとaccepted backward retryはなかった。`face` はJv gateに境界面だけの状態moment形成を重ねた版である。

| 条件 | base FLD時間、55 steps [s] | gate/base、同一repeatの比 | face/base、同一repeatの比 | Newton/FGMRES、60 steps |
|---|---:|---:|---:|---|
| wide | 中央値15.810 | `1.011` (`0.965–1.016`) | `0.626` (`0.613–0.633`) | 全版 `60/240` |
| sharp | 中央値52.712 | `0.873` (`0.824–0.876`) | `0.626` (`0.601–0.632`) | base `240/1140`、gate/face `180/957` |

55-step全体のcritical-path wall比はface/baseでwide `0.655`、sharp `0.634`。baseの最大最終非線形L2はwide `2.87e-14`、sharp `2.40e-14`、gate/faceはwide `2.87e-14`、sharp `9.37e-14`。最大true linear relative residualは全版で所定閾値 `1e-10` 以下。CSV `results/results_default5.csv`、図 `results/figure_default5.pdf`、再生成 `analyze_default_smoothing.py` と `plot_default_performance.py`。本測定のraw全rank記録はXD `default5_wide_60/`、`default5_sharp_60/`。

### `post_schur_smooth` の役割と必要性

ソース `src/linear_solver/schur_linear_solver_driver.cpp` と `src/linear_solver/linearMG/linearMG.cpp` では、FGMRESとMG-V-cycleが終了し、補正をMeshBlockへ戻して境界交換した**後**に `SchurCorrectionSmoother::Apply()` が呼ばれる。これはMG-V-cycle内部の `npostsmooth=2` とは別のJacobi掃引である。したがってFGMRESを使っているという理由だけでは冗長と判断できない。

32-rankの同一1-step問題で `handoff_diagnostics=true` とし、`post=0/16` の補正を比較した。FGMRESから取り出した後のcomposite Schur相対残差は両者 `4.48068e-12`。`post=16` の後は `1.29956e-16`、`post=0` は `4.48068e-12` のままだった。最終Erは正で、両設定の1-step最終場のvolume-weighted相対L1差は `1.38e-20`、最大絶対差は `4.34e-19`。これは線形補正の磨き込みを示すが、この1-step問題で目に見える物理差はない。

60-step・5ノードのwideでは、`post=0` のbase/gateがともにNewton `120`・FGMRES `840` 回だったのに対し、`post=16` では両者 `60/240` 回になった。一方sharpではbaseのNewtonは両設定 `240` 回、gateは `post=0` の `120` から `post=16` の `180` 回になった。従って16回があらゆる条件で最適とは言えないが、0へ一律変更する根拠もない。既定値は維持し、1/2/4/8回の追加screen（job `366295`）で中間値を調べる。異なるjob間の絶対秒数を厳密なペア比として扱わない。

### Guard付き高次界面では別の結論になる

guarded quadratic stencilを有効にした**同一binary**の5ノード各3組比較（job `366291` wide、`366292` sharp）では、両条件とも正常収束、true linear residual `1e-10` 以下、accepted backward retryなしだったが、`post=16` のwideでguard有効/無効のFLD時間比が中央値 **`3.289`**（範囲 `3.256–3.340`）となった。guard無効はNewton/FGMRES `60/240`、有効は `180/1020`。sharpでは有効/無効比 `0.729`（`0.684–0.729`）、反復は無効 `240/1140`、有効 `180/795`。この比較はguarded stencilとその厳密Jvの複合効果であり、境界面だけの状態moment形成は両条件に含まれる。CSV `results/results_guard_default5.csv`、図 `results/figure_guard_default5.pdf`。別binaryの既存`post=0` guard試験ではwideの時間比が約1.009だった。異なるbinary間で比を直接差し引けないが、通常MG設定を省略した性能結論は危険である。

原因切り分けのため、**実際のSchur Jv**を用いてFGMRES補正の残差を前後で再計算する独立診断版を作った。32-rank・1-stepの同一問題では、guard無効のtrue relative residualはFGMRES後 `4.43e-12`、16 Jacobi sweep後 `1.90e-16` に改善した。一方guard有効では `4.92e-11` から **`3.79e-7`** へ7700倍以上悪化した。これは既存handoff診断の7点stencil residualとは異なり、guarded faceを含む`AthenaSchurLinearSystem::Apply()`による値である。`SchurCorrectionSmoother::Apply()` は7点係数だけで更新し、guarded quadraticの非局所界面作用素を含む`SyncCorrectionFaceMoments()`を各sweepで行わない。したがって、guarded modeに16回の後段Jacobiをそのまま適用するのは数学的に整合していない。診断版はopt-in追加matvecを含み、性能比較には使っていない。再生成script `analyze_post_true.py` とCSV `results/results_post_true.csv`、raw `post_true_diag.tar.zst`を保存した。

統合候補は**guard env flagが明示的に要求された場合に限り**、入力でpost sweepが指定されなければ0とし、通常経路の既定値16を維持する。明示的に非零値を指定した場合は警告を出して指定値を尊重する。constructor時点ではFLDのshared-face modeがまだ設定されていないため、完全に構成済みのguard predicateではなく明示的なenv requestを用いる。小規模12-stepの入力省略/明示指定の4条件で設定値とHDFのbitwise一致を確認した。これはguarded mode専用の安全策であり、publication solverの既定値変更ではない。より一般の作用素整合post smootherを作ることは別課題であり、FGMRESが真の残差まで収束している現状では追加コストの根拠がない。

## 2026-12-17追加：post sweep感度とguard統合候補の直接測定

5ノードの中間post sweep screen（job `366295` guardなし、`366319` guardあり）はすべて正常終了した。両者は**異なるbinary**で、各post値は1回ずつの逐次screenであり、時間比の統計比較には使わない。60 steps中のNewton/FGMRES合計は次の通り。guardなしのwideはpost=1/2/4/8で`120/840`、`120/840`、`120/814`、`120/722`、sharpは`180/958`、`180/957`、`180/957`、`180/957`。guardありのwideは`180/1065`、`180/1017`、`180/1020`、`180/1020`、sharpは`180/797`、`180/798`、`180/796`、`180/795`。全16 runが60 step収束し、真の線形残差は`1e-10`以下、accepted backward retryなし。詳細秒数と全rank確認結果は`results/results_post_sweep5.csv`。post=0/16の先行系列は別job・別cohortとして保持する。

独立した32-rank・1-stepの**実際のSchur作用素**診断（job `366405` guardあり、`366406` guardなし）で、FGMRES直後とpost掃引後の真の相対残差を測った。guardなしはpost=0/1/2/4/8/16で順に`4.431e-12`、`2.977e-14`、`5.636e-16`、`1.898e-16`、`1.898e-16`、`1.898e-16`。guardありは`4.917e-11`、`3.782e-7`、`3.795e-7`、`3.795e-7`、`3.795e-7`、`3.795e-7`。**guardなしでは平滑化が実際の残差を減らすが、guardありでは最初の1掃引から約7700倍悪化する。** この局所診断でguardなしの4回と16回が同じ丸め精度に達しても、多step・多問題で16回が不要という結論にはしない。診断matvecの追加費用は性能測定に含まない。CSV `results/results_post_sweep_true.csv`、図`results/figure_post_sweep_true.pdf`、解析`analyze_post_sweep_true.py`、作図`plot_post_sweep_true.py`。

統合候補branch `codex/wor216-guard-ready-20261217`（本測定時のsource内容は後のcommit `b49c3b7c5` の`src` tree `c66a9f6f57e42433f27170ffe6749fc81f43bf41`と同じ、binary SHA256 `1a4b73d42fef53a2d80363966b18d8925986f1ff0a4f4d6e5d57ac854571fd88`）で5ノード直接比較を行った。job `366356` のsharp 1-step pilot、`366397` wide・`366398` sharpの60-step各3組がすべて正常終了。guardなしは従来の未指定post=16、guardありはopt-in時の未指定post=0。**同一binary・同一入力・同じ560-rank配置で、各repeat内でoff/onを交互に実行**した。全rankの55-step計測記録を検査し、rank最大時間をcritical pathに採用した。全runの60 Newton solveは収束、真の線形残差は`1e-10`以下、stagnationとaccepted backward retryはゼロ。性能測定は終端HDFを出さず、物理量の正値性・保存性・restart/OpenMPは別の12-step回帰で確認した。

| 問題 | guardなしFLD時間中央値 [s/55 steps] | guardありFLD時間中央値 | guardあり/なし、paired中央値（範囲） | Newton/FGMRES、60 steps（なし→あり） |
|---|---:|---:|---:|---|
| wide | `9.614` | `22.446` | `2.345` (`2.298–2.433`) | `60/240` → `120/725` |
| sharp | `38.377` | `19.604` | `0.502` (`0.489–0.525`) | `240/1140` → `120/600` |

全step wall critical pathのpaired比中央値はwide`2.168`（`2.128–2.243`）、sharp`0.514`（`0.501–0.537`）。MG V-cycle報告数はwide`60→120`、sharp`240→120`。この比は**guarded離散化＋厳密Jv＋両方式で異なる安全なpost既定値**の実用上の複合差であり、補間一箇所の純粋な費用や一般のapplication速度を示さない。wideでは元方式のpost=16がNewtonを各step1回に抑える一方、guard modeはpost=0で各step2回を要し、約2.3倍遅い。sharpではguard modeの反復減が費用を上回り約半分の時間になる。これらはguardの全用途での高速化を主張する結果ではなく、guardをopt-inのままにする理由でもある。CSV `results/results_post_sweep_ready5.csv`、図`results/figure_guard_ready5.pdf`、解析`analyze_post_sweep_ready.py`、作図`plot_guard_ready5.py`。

本測定binaryと中間screen binaryは異なる。screenはpost値の反復感度、直接比較は統合候補の実用性能として、別々に解釈する。

## 高速化案と精度向上案の優先順位

1. **Jv gateの採用候補**：正確な線形化の物理的利点は明確。sharpで大きく速く、wideでは追加通信を大部分省く。ただしwideの5ノード中央値は約2.5%増でばらつきもあるため、他の本番負荷、長時間restart、10ノード以上の通信費を確認してから既定化を判断する。
2. **Guarded補間はopt-inで保持**：局所精度・正値性の改善は実測済みだが、専有1ノードではguard有効時のFLD solverが既定版の約1.183倍。FGMRES回数の少なさだけで総計算時間は決まらない。5ノードsharpの同一binary対比較ではguard有効/無効FLD時間比が中央値 `0.605`（3組、`0.590–0.611`）で、有効時Newton/FGMRESが `120/600`、無効時 `240/1191`。このbranchではguard有効時のJv修正も同時に働くため、この比は**補間とJv整合の複合効果**である。wideではFLD時間比中央値 `1.009`（`0.909–1.026`）、有効時Newton/FGMRES `120/725`、無効時 `120/840`。FGMRES回数は減っても高次補間の計算費でほぼ相殺された。wideの1組目は無効時だけ全体に遅く、比 `0.909` は有効値として保持する。
3. **境界moment形成の局所化**：`SyncInterfaceFaceMoments()` は全cell×6 faceを走査する。8³ MeshBlockでは従来3072 cell-face組のmomentを作り、新試作では6境界面×64で384組（1/8）を作る。補間式は変えない。32-rankのJv診断とsharp/coupled/cosine回帰を実施したところ、rank 0の全global Jv診断行は基準版とSHA256が完全一致し、sharp/coupledの各13 HDF、cosineの2 HDFは全データセットが各保存時刻でbitwise一致した。専有2ノード・224 ranks、60 steps、5 warm-up + 55測定、3組交互の同一条件比較では、gate版に対するFLD solver時間比の中央値がwide `0.638`（範囲 `0.636–0.654`）、sharp `0.651`（`0.646–0.659`）だった。専有5ノード・560 ranksの同様の3組ではwide `0.715`（`0.636–0.718`）、sharp `0.692`（`0.674–0.709`）。5ノードのwall critical-path比はwide `0.728`、sharp `0.704`。全runでNewton/FGMRES/MG報告値、真の線形残差、非線形最終残差は対照と一致し、retryなし。wideの3組目はgateだけ全rankが約4秒遅く、FLD比が`0.636`に下がったので、他の2組と矛盾する値として除外せず保持した。改善幅は5ノードでも大きいが、他のAMR配置で確認する前に既定化しない。generic restrictionが内部momentも読むため、境界面以外を残さない変更を広いAMR配置に一般化するには追加監査が必要。
4. **精度の支配箇所を測ってrefinement**：滑らかな可変係数試験では非細分化領域の誤差が支配した。保存済み結果では同一cell数のrefinement配置を変えるだけでL1が65.1%減った。これは結果を見て選んだ配置であり、production indicatorではない。独立問題を用いてface flux差、係数勾配、局所離散残差を候補指標として検証する。
5. **係数を考慮したface transmissibility**：高いopacity contrastでface diffusion coefficientとnormal gradientの組合せを独立のmanufactured-solutionで調べる。現行common-face flux、物理残差、Schur Jvの整合を保つ必要がある。新しい平均化則を結果なしに採用しない。
6. **MG前処理のコスト**：V-cycle数、level別通信、全reduce、smoother、coarse-grid処理を区間計測し、guardで追加されるcommunicationを分離する。過去のMG 1/1試行は局所Gaussianで約9%速かったが、smoothでFGMRESが67→84となり約1.4%遅かった。単一問題を理由に既定値は変えない。

広い最適化候補も既存WOR-183の実測と照合した。同じXD2000でも旧3D weak-scaling sampleの20ノード損失ではPMPIの`MPI_Test`と`MPI_Allreduce`が大きく、rank配置の変更で約5.8%速い例があった。一方、AVX幅強制、one-sync GMRES、dot積の単純な融合、MPI polling削減には再現性ある改善がなかった。今回の局所SMR・2/5ノード試験へ旧sampleのボトルネック比率を転用しない。次の計測は本候補の`SyncInterfaceFaceMoments`、MG各level、通信待ちの区間を同一runで分解するのが合理的である。資料は `tst/nrfld_validation/performance_review_20261204/notes/wor183_remaining_headroom_20261129.md`。

関連文献として、[Feng et al. (2018)](https://doi.org/10.1016/j.jcp.2017.09.065) は線形/二次の粗細ghost補間とflux balancingを区別している。[MPI-AMRVAC FLD](https://ir.cwi.nl/pub/31475/31475.pdf) は可変拡散係数をfaceで調和平均する実装例を示す。[Overton-Katz et al. (2023)](https://onlinelibrary.wiley.com/doi/full/10.1002/fld.5165) は高次補間のboundednessと保存性を併せて扱う。いずれも現在の非線形FLD作用素に無検証で移植できる根拠にはならない。

## 再現性と保留事項

入力・Slurm script・解析scriptはこのdirectory、数値CSVは `results/`、全rankログ・全rank timer JSON・初期HDF・source/binary/input SHA・Slurm配置は `/mnt/d/output/simulation/wor216_multinode_20261216/`（XD原本 `/work/mizutaniks/wor216_multinode_20261216/`）。raw archiveは `timing_sharp.tar.zst`、`timing_wide.tar.zst`。`/usr/bin/time` のmax RSSはmpirun親processの値であり、rankごとのpeak RSSと誤認しない。Slurm `hydra_bstrap_proxy` stepのMaxRSSもrankごとの値ではない。

Guard候補に境界moment局所化を移した専有2ノード試験では、状態momentだけを限定した場合に元のguarded版に対するFLD時間比がwide `0.638`、sharp `0.593`（各3組）だった。数値回帰では32/112 ranksのJv診断、coupledとsharpの全保存HDFがbitwise一致した。実装・条件・注意点は別報告 `tst/nrfld_validation/wor216_guard_face_opt_20261217/REPORT_JA.md` に記録した。補正momentも限定した試作（job `366119`）、受信側走査も限定した試作（`366125`/`366126`）は完了したが、各2ノード3組で一貫した追加高速化がないため正式候補に含めない。状態moment限定版と全く同じJv global行およびHDFを得た。

`post_schur_smooth=0` の系列は探索設定、`16` の系列は元の多階層既定設定である。通常設定のpilot job `366121`/`366122` と60-step本測定 `366260`/`366261`、中間post値screen `366295`/`366319`、統合候補pilot `366356` と本測定 `366397`/`366398` は完了し、本報告に系列を分けて記録した。guard付きの統合候補では後段7点smootherの作用素不整合が見つかったため、**guard opt-inに限り**未指定時のpost値を0とする。production/publication sourceは未変更。

通常設定5ノードの全rank元データ（default/guard、wide/sharpの4系列）はD driveの `default5_guard_default5_raw.tar.zst` に保存した。tarの33,868 entryと4系列directoryを読み切って検査済み。圧縮ファイルのSHA256は `4be710fbd3e2580f2b6271dfdef2faa1199c74ea348268a611525886225d880e` で、隣接する `.sha256` にも記録した。

今回追加した中間post sweep、統合候補pilot/本測定、真の残差診断の全rank元データはD drive `post_sweep_guard_ready_raw.tar.zst` に保存した。tarの34,263 entryを全て読み切り、12のroot entryを確認した。SHA256は `5fee4c5835b968035e6892b75c67d7fc8928e673db806b08e2bebd4be0475daf`（隣接する `.sha256`にも保存）。
