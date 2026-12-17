# WOR-216/232：guarded界面のface moment形成を境界面へ限定する試作

2026-12-17。独立実験branch `codex/wor216-guard-face-opt-20261217`。基準はguarded normal quadraticのopt-in候補 `d8d3195f7b573b0330d1f5c4acc7c58ad74955d9`。publication固定source `54494e9e`、production default、論文TeXは変更していない。このbranchの状態moment限定は `c8c3ea90b78108bd79095f4a4f18c8aa37636bbe`、補正moment限定は `32b582a65443de9ed7fe5aff057d501cadb1638f`。後者は前者を含む。`CenteredFaceTrial()` は従来の全セルloopを維持する。

## 何を減らしたか

`SyncInterfaceFaceMoments()` が各MeshBlockのすべてのセルで6方向のmomentを作っていた。8³ blockでは3072組だが、物理的な共通face fluxに使う境界面上は384組。最初の試作ではこの384組だけを計算する。`SyncCorrectionFaceMoments()` はFGMRES actionごとに全セル・6方向を走査していた。二段目ではguarded modeで粗い隣接blockに接するfaceだけの補正momentを形成する。界面補間式、mask、Newton/FGMRES閾値、MG設定、flux coefficientは変えない。補正momentの交換・受信、一般のAMR通信ルーチンはそのまま。

一般の`CellCenteredBoundaryVariable::LoadBoundaryBufferToCoarser()`はmoment配列の内側セルもrestrictionの際に読む。現行の合成作用素で使うface layerは別途上書きされるが、未使用のghost層・cornerを含む将来の処理まで数学的に保証したわけではない。今回の試作はまず既存の作用素・配置でbitwise回帰を要求する。

## 数値回帰

XD2000の正常最適化buildで、guarded mode有効、MPI 32/112 ranksのJv診断、adaptive gas–radiation結合12 steps、sharp Gaussian 12 stepsを実行した。状態moment限定版も、状態+補正moment限定版も、rank 0の全global Jv診断行のSHA256が元のguarded版と一致した。結合問題の13保存時刻、sharp問題の2保存時刻にある全HDFデータセットは各候補と元のguarded版でbitwise一致した。全solveは収束し、元の正値性・保存性の結果を保持した。実行jobは状態限定build `366113`、検証 `366114`、補正限定build `366116`、検証 `366118`。状態限定binary SHA256は `723da9b4c9ebb133814e66b6c5302467d1fe86738f6b061ed45d8c37b13f3a4b`、補正限定まで含むbinaryは `520b2b2ace9ec467da2d4cca157cdc6126f79ef02145071b510173574a22e3a2`。raw input、rankログ、HDF、source/binary SHAは `/mnt/d/output/simulation/wor216_multinode_20261216/guardface_check.tar.zst` と `guardface2_check.tar.zst`、XD原本は `/work/mizutaniks/wor216_multinode_20261216/`。HDF比較は兄弟directoryの `compare_hdf_series.py` で再生成できる。

## 専有ノード性能

同じbinary系列、同じ入力、112 MPI ranks/node、2 CPUs/rank、`OMP_NUM_THREADS=1`。60 stepsのうち最初の5 stepsをwarm-upとし、全rankのcritical-path timerを測る。3組の実行順を交互に変え、収束・反復回数・真の線形残差を確認する。`post_schur_smooth=0` は先行比較用の実験設定。通常default `16` の別系列はWOR-216の5ノードpilotから確認する。

| 変更 | 2ノード wide FLD時間比 | 2ノード sharp FLD時間比 | 判断 |
|---|---:|---:|---|
| 状態momentだけ境界面限定 / 元のguarded版 | `0.638` (`0.581–0.638`) | `0.593` (`0.592–0.600`) | 大きく短縮。全run収束・反復/残差一致 |
| 状態+補正moment限定 / 状態moment限定 | `1.000` (`0.982–1.003`) | `0.977` (`0.956–1.004`) | 効果は小さく、sharpの3組にばらつき |
| さらに受信側走査限定 / 状態+補正moment限定 | `0.991` (`0.983–1.008`) | `1.017` (`1.007–1.121`) | 一貫した高速化なし |

追加の補正moment限定のjobは `366119`、受信側走査限定のbuild/回帰/性能jobは `366124`、`366125`、`366126`。いずれも正常終了した。受信側限定版は状態+補正限定版と、32/112-rankの全global Jv診断行64行のSHA256が一致し、coupledの13保存時刻・sharpの2保存時刻にある全HDF datasetがbitwise一致した。全runで収束と反復/残差一致を確認した。性能上は状態moment限定以降の追加変更を採用する根拠がない。

状態moment限定のみを統合向け候補とする。元のguarded branchとJv gate branchは別系列であり、統合時に物理残差・Schur作用素・境界交換の整合を再確認する。特に複雑なAMR edge/corner、restart/regrid、OpenMP、通常MG設定を追加gateとする。この実験branchの後続二試作はproductionへ持ち込まない。

状態momentだけの専有2ノードjob `366115` は各条件3組・各60 stepsを完走した。最初5 stepsを除いた55-stepのFLD solver critical-path比は上表の通り、step全体のwall比の中央値はwide `0.652`、sharp `0.609`。全runでNewton/FGMRESの回数、true linear residual、nonlinear final residualが対照と一致し、stagnation/retryなし。rawの全rankログとtimer JSONはXD `guardface_timing/`、CSVは兄弟directoryの `results_guardface_2node.csv`（`analyze_stateface.py --directory guardface_timing --reference orig --candidate face --nranks 224`）。
