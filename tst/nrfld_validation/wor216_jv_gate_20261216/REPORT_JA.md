# WOR-216/232: 現行版と厳密 Jv 候補の物理・性能比較

2026-12-16。基準は publication 固定 commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`、`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`。厳密 Jv の最初の候補は `004a1d5d5f9d01a82f30584179bab60e93d93a17`、draft PR #19。ここでの gate 候補はその上にだけ加えた独立実験であり、publication / production default は変更していない。高次 guarded normal quadratic は全試験で無効。

## 現行版と何が違うか

現行版は、粗細界面の輻射エネルギーに正値制限付きの接線補正 `C(u)=θ(u)T(u)` を使う。物理残差にはこの完全な補正が入る。一方、行列なしの Schur/Jacobian-vector product (Jv) は制限が働くときに `T δθ` と、coarse 側の共通 face に対応する方向微分を欠いていた。厳密 Jv 候補は `δC=θδT+Tδθ` を使い、通常の correction 境界交換後に fine face moment を追加同期する。物理残差、拡散 flux、EOS、solver tolerance、既定の補間法は変えない。従って期待される利点は物理モデルの変更ではなく、Newton の線形化と物理残差の一致、および難しい条件での収束頑健性である。

追加同期を毎 Jv で行うと、制限が全く働かない問題でも通信費が生じる。gate 候補は各 Newton state の正値制限発動を全 rank で一度だけ判定し、どの粗細 face でも `θ=1` のときは追加同期を省く。制限が一つでも働けば厳密 Jv と同じ同期を行う。判定の `MPI_Allreduce` は残る。centered-face trial にはこの省略を適用しない。limiter の枝が切り替わる点は微分不能なので、状態で選ばれた枝の方向微分として扱う。

## 数値的な正しさ

| 試験 | 現行版 | 無条件厳密 Jv | gate | 解釈 |
|---|---:|---:|---:|---|
| sharp 3D Gaussian、可変係数、SMR、coarse/fine face Jv 相対 L2 | `5.3393e-7` | `1.5919e-12` | `1.5919e-12` | active limiter の線形化を修正 |
| 同上 Newton 方向の Jv 相対 L2 | `1.1559e-4` | `3.7406e-11` | `3.7406e-11` | gate の active branch を確認 |
| wide 3D Gaussian、同じ SMR、Jv 相対 L2 | `9.6691e-13` | `9.6691e-13` | `9.6691e-13` | limiter 非発動の代表例 |
| smooth Gaussian、Jv 相対 L2 | `5.1775e-13` | `5.1775e-13` | `5.1775e-13` | 同上 |

12-step の 3 問題を同じ binary 設定、入力、閾値 `1e-10` で実行した。3D sharp/variable-coefficient SMR、adaptive coupled FLD、三次元 oblique cosine diffusion の保存済み輻射 HDF は、現行版・無条件厳密 Jv・gate で全時刻 bitwise 一致した。各順の Newton/FGMRES 合計は `24/126`、`42/289`、`12/80`。coupled 試験では各版に同じ accepted backward retry が 1 回あった。coupled の full `prim,uov` HDF では初期・最終の密度、圧力、三速度成分、輻射を含む 90 行の比較がすべて bitwise 一致。これは調べた条件で収束した物理解が不変という意味であり、一般の初期条件での一致の証明ではない。

三次元 cosine は fixed limiter `1/3`、radiation-only、周期境界、`t=0.003`、12 個の同一固定 step。各セルの analytic backward-Euler cell average に対し、全版とも volume-weighted `L1=4.6449217e-6`、`L2=1.2794702e-5`、`Linf=2.4555730e-4`。`Er_min=0.95119`、全輻射エネルギーの最大相対 drift `1.22e-15`。coupled 試験の最大質量 drift `8.57e-15`、gas+Er 全エネルギー drift `2.04e-16`。この参照解は空間精度の確認であり、Jv 修正による物理解の改善を意味しない。

より狭い輻射 pulse と gas coupling を併用した adaptive 12-step 対照も実行した。現行版・無条件厳密 Jv・gate はいずれも Newton `42`、FGMRES `291`、同じ accepted backward retry 1 回、質量 drift `7.94e-15`、gas+Er 全エネルギー drift `3.04e-16`。初期・最終 HDF の `Er` と `rho` は bitwise 一致。gas 圧力の最大差 `1.78e-15`、速度の最大差 `4.24e-21` で丸め誤差の大きさ。無条件厳密 Jv と gate の全 primitive field は bitwise 一致した。

sharp Gaussian、radiation-only、可変係数、固定 3D SMR の 12-step 対照では、現行版が Newton `48` / FGMRES `228`、無条件厳密 Jv と gate は `24` / `108`。全版が同じ `t=3e-7` まで収束し、輻射の最大相対保存 drift `6.45e-16`、`Er_min=1e-8`。厳密 Jv の最終までの 13 HDF は現行版と bitwise 同一ではないが、Er の全時刻相対 L1 差 `1.877e-16`、最大差 `4.963e-15` で丸め誤差レベル。無条件厳密 Jv と gate の 13 HDF は bitwise 一致。つまり今回の改善は主に収束速度であり、測定した物理解には有意な変化を生じていない。

## 高速化試験

XD2000、M-test-a の専有 1 node、112 MPI rank、2 CPU/rank、`OMP_NUM_THREADS=1`、Intel oneAPI MPI、HDF5 parallel、double、`-O3 -std=c++11`。root `64^3` + 中央 box 1 段 SMR、MeshBlock `8^3`。60 step のうち最初の 5 step を warm-up、残る 55 step の FLD solve critical-path 時間を全 rank の JSON から取った。I/O は計測区間外。Newton `120`、FGMRES `606` は wide case の全 run で同じ。下表の比は各対の「候補 / 現行版」の中央値で、3 対の探索結果。基準の実時間や測定順は raw CSV を参照。

| 方式 | wide case の FLD solve 比 | 判断 |
|---|---:|---|
| 無条件厳密 Jv | `1.13` | 正しいが制限非発動時にも通信 |
| face 処理だけを局所化 | `1.12` | 安定した改善なし |
| 既存境界通信に追加 moment を載せる案 1/2/3 | `1.19 / 1.18 / 1.20` | 計算と pack 費が増え、不採用 |
| gate | `1.003` | 3 対のうち 1 回に `1.313` の遅い値あり。除外しない |

smooth 入力の gate / 現行版は 3 対で `0.9931` (範囲 `0.9901–1.0074`)、無条件厳密 Jv は `1.1220`。wide の追加 6 対では gate / 現行版の FLD solve 比が `0.9956, 1.0071, 0.9948, 1.0013, 1.0109, 1.0106`、中央値 `1.0042` (範囲 `0.9948–1.0109`) で、別の run set でも実用上同じ時間を確認した。最初の wide 3 対にあった `1.313` の遅い 1 run は正常収束で、原因未確定。統計から恣意的に除かない。

active limiter の sharp 60-step 入力では、3 対の各 run が全て収束した。現行版は Newton `240`、FGMRES `1140`、無条件厳密 Jv と gate はいずれも `120`、`540`。FLD solve の run 中央値は現行版 `23.5511 s`、無条件厳密 Jv `14.3038 s`、gate `14.1288 s`。各対の比の中央値はそれぞれ `0.6062`、`0.5999`。現行版 1 回目は `27.4989 s` と他 2 回 (`23.5511`,`23.5254 s`) より遅いが、有効値として保持する。したがってこの問題では Jv 整合性の改善が Newton/FGMRES 回数を減らし、追加通信費を上回る。別の workload へ一律に適用できる速度比ではない。

## 再現性と採否

raw: `/mnt/d/output/simulation/wor216_jv_speed_20261216`、XD 原本: `/work/mizutaniks/wor216_default_jv_20261216`。この directory の `inputs/`、解析 script、`results/` に小容量データを置く。binary SHA256: 現行版 `06951c6ca8e1e0d6e8de5df82fbce368629bbc169d98883c537ae57bf2b6dd5d`、無条件厳密 Jv `6cfaea64069d8271afdc9c6b4978866f863dc40ed99376f4b7981bfc9839599e`、gate `8e0c4962d4167c0e85caaba7565f5275130000a5569238cfde302f0358df25f6`。full source file SHA、入力 SHA、job script、全 rank JSON、ログ、HDF は raw に保存。negative trial の source snapshot は raw の `trial_sources.tar.zst`。主要 Slurm job: gate build `365606`、pilot `365607`、回帰 `365608`、wide timing `365609`、smooth timing `365610`、wide Jv `365611`、coupled full HDF `365612`、追加 wide timing `365613`、sharp timing `365615`、sharp coupled `365616`、sharp radiation-only `365617`。

gate は exact Jv の演算を必要時だけ行う実験候補。`MPI_Allreduce` の大ノード数への影響、複雑な edge/corner、restart/regrid、active limiter の長時間実運用は別途確認が要る。production への統合は提案しない。まず draft PR の独立レビュー対象とする。
