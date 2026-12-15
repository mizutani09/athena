# WOR-216/232: publication stencil の粗細界面 Jv 整合性診断

2026-12-16。固定 publication source `54494e9ee31c8abf87e2a7b9429748516383dd5d`、`HEAD:src=62db17d416cd7f2e733b134d95f939a7c33746cf` から独立 worktree を作成した。ここでいう「default」は固定版の共通 face flux と正値制限付き coarse-side tangential reconstruction を指す。高次の guarded normal quadratic は**無効**。本作業は補間法の変更を含まない。

## 結論

Jv の粗細界面での不一致は実在し、今回の修正で有限差分診断値を `5.3393e-7` から `1.5919e-12`（coarse/fine face の相対 L2）へ下げた。Newton 方向では `1.1559e-4` から `3.7406e-11`。この改善は solver tolerance を緩めず、物理残差や採用済み解を変更せずに得た。

一方、112 rank の同一専有ノード対比較では、修正後の FLD solve は中央値で **1.128 倍（12.8%長い）**。全 step 時間は 1.120 倍。三組の独立測定で FLD solve 比は 1.1250、1.1280、1.1405。主な費用は `δθ` の算術ではなく、粗側 correction が届いた後に正しい subface moment をもう一度通信することにある。面のみに計算を限定しても、従来の全セル処理の 1.1395 倍から 1.1280 倍への改善にとどまった。

**正確性を優先するなら独立した採用候補としてレビューする価値がある。** この 12-step 回帰では解と反復回数は変化しなかったので、現状で「旧 Jv が物理解を誤らせた」とまでは主張できない。高次 guarded 補間の採否とは独立に判断する。publication 固定版、production default、論文 TeX は変更していない。

## 原因と修正範囲

正値制限した接線補正は `C(u)=θ(u)T(u)`。旧 correction ghost と coarse 共通 face moment は `θ δT` に相当する項だけを扱い、active limiter branch の `T δθ` が欠けていた。従って物理残差と Schur/Jv は異なる線形化を使用していた。今回 `δC=θδT+Tδθ` を計算し、同じ値を fine ghost と coarse 共通 face の correction に使用する。limiter の最小 subface が入れ替わる点は微分不能なので、現在の Newton 状態が選んだ枝を使う。

通常の fine-to-coarse buffer pack 時点では coarse correction がまだ受信されていない。この段階で coarse-dependent `δθ` を評価する試作は smooth Jv 誤差が `8.7168e-6` に悪化し、別の試作では FGMRES 200 回後に失敗した。採用候補は通常の correction boundary exchange **後**に fine subface moment を同期し、coarse ghost を面積重み付きの `δĒ/D̄` で置き換える。この順序で初めて 1e-12 台の一致を得た。失敗した試作は結果から除外し、raw log は保存した。

変更は `src/utils/nrfld_face_reconstruction.hpp`、`src/bvals/bvals_refine.cpp`、`src/nr_multigrid/NRFLD.cpp`、`src/linear_solver/schur_athena_system.cpp`、Jv 診断入口の `src/nr_multigrid/NRFLD_jacobian_diagnostic.cpp`。`src/pgen/nrfld_diff_amr_interface.cpp` の追加は検証用の 3D Gaussian・可変係数設定のみで、基準版と候補版に同一ソースを使用した。`src/bvals/cc/bvals_cc.cpp` は固定版から変更していない。均一格子では新しい moment sync は即時 return する。

## 数値検証

| 試験 | 基準版 | 候補版 | 判定 |
|---|---:|---:|---|
| 3D sharp Gaussian、可変係数、固定 box SMR、coarse/fine face Jv、smooth 方向 | 5.3392957e-7 | 1.5919302e-12 | 相対 L2、7304 cells、ε=1e-4 |
| 同上、Newton 方向 | 1.1558920e-4 | 3.7406059e-11 | 同条件 |
| 3D 可変係数 AMR、12 steps | Newton 24、FGMRES 126 | 同左 | 13 HDF が全フィールドで bitwise 一致、retry なし |
| adaptive coupled FLD、12 steps | Newton 42、FGMRES 289 | 同左 | 13 HDF が全フィールドで bitwise 一致、accepted backward retry 1 回ずつ |

候補版の最終 face-only 実装で両回帰を再実行した。Er の最小値は `1e-8`。保存済み history では可変係数試験の全輻射エネルギー相対 drift は `7.65e-16`、coupled 試験の質量 drift は `8.57e-15`、gas+Er エネルギー drift は `1.89e-16`（基準版と同じ）。単一の smooth/active-branch Jv 検査は branch switch 自体の可微分性の証明ではない。

## 性能測定

XD2000 `cna075`、M-test-a、job `365564`、112 MPI ranks、2 CPUs/rank、224/224 CPUs を割当。`I_MPI_PIN=1`、`I_MPI_PIN_DOMAIN=core`、`OMP_NUM_THREADS=1`。Intel oneAPI MPI、HDF5 parallel、double precision、`mpicxx -O3 -std=c++11`。同一 input、同一 64³ root + 中央 1 段 box SMR（MeshBlock 8³）、各 rank 内 55 measured steps + 5 warm-up。A/B の順番を 1 回目 base→Jv、2 回目 Jv→base、3 回目 base→Jv と反転した。全 6 run は正常終了。各 run の Newton 合計 120、FGMRES 合計 606、retry なし。全 rank の `PerformanceTimer` JSON から critical-path 最大値を集計した。I/O は測定区間から除外。`<nrfld>` threshold と FGMRES threshold はともに `1e-10`。

| repeat | base FLD solve (s) | Jv FLD solve (s) | 比 |
|---:|---:|---:|---:|
| 1 | 13.2268 | 14.9201 | 1.1280 |
| 2 | 13.2949 | 14.9572 | 1.1250 |
| 3 | 13.1725 | 15.0227 | 1.1405 |

これは sharp Gaussian、3D box SMR、可変係数という一つの負荷での測定であり、論文 weak scaling や全 FLD workload の一律な減速率ではない。MG/FGMRES 反復回数は同じだったので、追加費用は Krylov 回数増ではない。uniform grid、OpenMP を伴う実運用、長時間 collapse、centered-face trial を対象にした個別性能比較は未実施。

## 再現情報と残るレビュー項目

- 作業 branch: `codex/wor216-default-jv-consistency-20261216`。固定版からの独立 worktree。
- XD raw: `/work/mizutaniks/wor216_default_jv_20261216`。ローカル複製: `/mnt/d/output/simulation/wor216_default_jv_20261216`。
- 最終候補 binary SHA256: `6cfaea64069d8271afdc9c6b4978866f863dc40ed99376f4b7981bfc9839599e`。基準 binary: `06951c6ca8e1e0d6e8de5df82fbce368629bbc169d98883c537ae57bf2b6dd5d`。各 src file SHA と build log は raw root に保存。
- 本 directory の `inputs/`、`xd_*.sbatch`、`analyze_results.py`、`results/{jv,timing,regression}.csv` で input、job、解析を再現できる。主要 job: pilot `365554`,`365563`、回帰 `365560`,`365565`、性能 `365558`,`365564`。
- Review 前に確認したい範囲: limiter branch tie/zero、複雑な edge/corner refinement、restart/regrid を跨ぐ長時間実行、centered-face trial、別 MPI 配置。今回の検証は guarded high-order 実装全体を承認するものではない。

現時点で production/publication branch への merge は推奨せず、Jv だけの draft PR で著者レビューを受ける。性能の 12.8% は正確性のための測定済みコストとして明示する。
