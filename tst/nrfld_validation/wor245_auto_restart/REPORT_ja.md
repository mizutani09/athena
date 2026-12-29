# WOR-245: FGMRES restart幅の自動拡張

## 結論

WOR-238の薄い拡散支配の停滞は、真残差で検出してrestart幅20→50へ拡張すると救済できる。各Schur solveで毎回20から始め直す方式は遅い。一度拡張した幅を同じsolverインスタンスの後続solveでも保持する方式は、今回の難条件では固定50とほぼ同じ実行時間で完走し、正常条件では幅20のメモリを保った。難条件を経験した後のピークメモリは固定50と同程度で、拡張しても解けない条件や、線形収束後にNewtonが止まる条件もある。よって**既定化は推奨しない**。必要な問題に対する固定50設定は現時点で再現性が高く、自動方式は限定的なopt-in候補である。main、既定値、論文には変更を加えていない。

## Source、比較条件、判定

独立worktree `codex/wor245-auto-restart-20261229`。WOR-238でDを選択した親commit `9ab5e64c4ee6455ee0632b02d96424ab8aa51a14`、元の`src/` tree `9449fe7c72085ede5af0de83c055359066720f80`から作成した。変更はFGMRES診断用の環境変数と記録、再現scriptのみ。報告表の対照計算は同一診断binary SHA-256 `e0322788234c82485861a679642788dbe4123b9381001926f3264266e62c4672`で実施した。WOR-238 input SHA-256 `b8db8e37f0e935b9a10117b7c69800f2855f7c665b4c7e4e6afa15b329c5f6b1`。初期pilotの別binaryによるrunはraw一覧に残すが性能集計から除外した。

測定時sourceはcommit `13889c689d049960056e52cfb0d132f251b502f7`、`src/` tree `4607535e7a3fc0815276a97cf45e8e7c13f6c52c`。後続のMeshBlock構成変更でworkspaceを作り直す場合に、保持したrestart幅まで確保する安全修正を加えた最終診断候補はcommit `7d3929408b9db25e9444d7b02cf1dc1e0dafbe8b`、`src/` tree `5f164a7277832024d23d5216b8d6031eda4e3dfc`、binary SHA-256 `7ef5ce87c61fdbc00c06f499f9af0beecb94f6186c0b524c9d68d9765a208a31`。最終binaryで正常・難条件、2/4 rank、basis再利用あり/なしを再実行し、難条件の最終保存場は測定時binaryとbitwise一致した。安全修正後の動的regrid自体は未試験であり、既定化を保留する理由の一つである。

2 MPI rank、16³ MeshBlock、RK/物理設定、MG V-cycle 1回、真の線形相対残差目標`1e-8`、Newton閾値`1e-10`、CFL`0.002`を共通とした。通常は32×16×16で一様に近いopacity、難条件1は64×32×32で右側opacity×0.1、難条件2は32×16×16で×0.001、限界試験は×0.0001。初期輻射場は斜めGaussian、可変flux limiter。`run_matrix.py`は各runの全CLI上書きと環境変数を`result.json`へ保存する。同一初期`user_out_var`配列は固定20、固定50、保持型自動方式の間でbitwise一致した。最初のSchur系の係数、右辺、初期値、前処理も、restart方針以外で変えていない。

自動方式は各restart境界で**独立に再計算済みの真残差** `||b-Ax||₂/||b||₂` を用い、連続2回の減少率 `r_new/r_old >= 0.98` で幅を20→50へ一度だけ拡張する。最大**総**反復数500と目標`1e-8`は変えない。切替時は同じ線形系の現在の補正`x`から続行し、失敗した物理timestepを受理しない。分岐はMPI全rank共通の残差normに依存する。2 rankと4 rankで完走し、最終`Erad`の相対L1差は`1.15e-14`。WOR-245診断binaryでは`ATHENA_WOR245_AUTO_RESTART=50`を明示した時だけ有効である。`ATHENA_WOR245_STICKY_AUTO_RESTART=1`で後続solveに幅50を保持する。

## 真残差と収束

| 条件・方針 | 結果 | 最初のSchur solve | 全線形反復数 | 備考 |
| --- | --- | ---: | ---: | --- |
| 通常、固定20・固定50・自動 | 全て完走 | 拡張なし | 101 | 7 solves、共通時刻`1e-4` |
| ×0.1、固定20/200 | 線形停止 | 200、真残差`0.993312` | — | 初回solve |
| ×0.1、固定20/500 | 線形停止 | 500、真残差`0.993312` | — | 上限のみ増加、停滞継続 |
| ×0.1、固定50/500 | 完走 | 88、真残差`2.55e-9` | 973 | 11 solves、時刻`1e-4` |
| ×0.1、毎solveで自動20→50 | 完走 | 128、真残差`2.29e-9` | 1683 | 9 solvesで再拡張 |
| ×0.1、保持型自動20→50 | 完走 | 128、真残差`2.29e-9` | 995 | 初回のみ40反復で切替 |

いずれの完走runも報告された各Schur solveの真残差は`1e-8`未満で、inexact、precision-floor、roundoffの例外的受理はない。×0.1の長めの共通時刻`1e-3`では固定50、保持型自動とも61 solvesで完走し、総反復数1452/1474、最終`Erad`相対L1差`3.9e-14`だった。保存状態の`rho`、`Pgas`、`Prad`、`Erad`は正。これは線形解法方針の比較であり、物理解の独立精度検証ではない。

restart幅の余裕は条件依存である。×0.1の短時間試験では固定32は後続solveで停止、固定40/50/64は完走したが、20→40保持型は後続solveで停止した。×0.001では固定32/40が停止、固定50/64と20→50保持型が完走した。×0.0001では固定50/64および20→50保持型は線形未収束で停止し、固定96/128では線形solveは目標を満たした後、外側Newtonのbacktrackingが尽きて停止した。幅の増加は万能ではなく、線形停滞とNewtonの停止は別に判定する必要がある。

## 時間とメモリ

性能値は真残差履歴の追加I/Oを切ったrunから取得した。warm-upなしの独立launchを各5回、同じ2 rank配置で順次実行し、実測範囲と中央値を併記する。`wall`は完全なAthena++実行、`linear`は各線形solveの内部計測時間の合計。RSSは20 ms間隔で`/proc`から2 rankの常駐メモリを合計したピークであり、MPI launcherのRSSではない。短い通常runではlaunch起動費の寄与が大きく、wall差の細かな順位は解釈しない。

| 条件・方針 | 完走 | wall中央値 [s] (範囲) | linear中央値 [s] | RSS中央値 [MiB] |
| --- | ---: | ---: | ---: | ---: |
| 通常、固定20 | 5/5 | 0.407 (0.387–0.407) | 0.046 | 101.0 |
| 通常、固定50 | 5/5 | 0.387 (0.387–0.407) | 0.044 | 104.5 |
| 通常、保持型自動 | 5/5 | 0.388 (0.387–0.407) | 0.044 | 100.4 |
| ×0.1短時間、固定20 | 0/5 | 2.548 (停止まで) | 1.862 | 301.4 |
| ×0.1短時間、固定50 | 5/5 | 6.094 (6.010–6.133) | 4.781 | 332.6 |
| ×0.1短時間、毎solve自動 | 5/5 | 8.598 (8.501–8.659) | 7.264 | 332.4 |
| ×0.1短時間、保持型自動 | 5/5 | 6.089 (6.034–6.313) | 4.753 | 334.9 |
| ×0.1長時間、固定50 | 5/5 | 12.038 (11.644–12.395) | 6.345 | 332.1 |
| ×0.1長時間、保持型自動 | 5/5 | 12.051 (11.706–12.358) | 6.412 | 335.4 |

固定20→50に伴うFGMRES basisは×0.1条件で1 rank当たり`10.75→26.48 MB`、2 rankの実測ピークRSS差は約31 MB。保持型自動は、難条件に遭遇した後には固定50と同規模のbasisを保持する。正常条件では拡張が起きず、固定50より約4 MiB小さいRSSだった。難条件で保持型自動と固定50のwall範囲は重なり、中央値差は短時間で`−0.1%`、長時間で`+0.1%`程度。固定50より速いという根拠はない。

## 採否と制限

固定50/500はWOR-238の既知の2条件を再現性よく救済する。保持型自動は、正常問題では小さなbasisのまま、難しい問題だけ救済する手段になり得る。しかし同一run内で一度でも拡張すればピークメモリは固定50と同等となり、線形未収束やNewton停止を保証しない。20→40の境界的な不成功もあり、検出閾値と拡張幅の選択には別問題での検証が要る。従って今回の結果だけでproduction defaultへ導入しない。必要な既知問題には入力の`nrfld/fgmres_restart=50`と`nrfld/linear_max_iterations=500`を明示する。自動化する場合は、全rank判定、総反復上限、真残差判定、例外的受理なし、workspaceの保持・破棄方針を仕様化して別途レビューする。

raw logs/HDF5と各runの`result.json`は`/home/kosuke/simulation/wor245_runs_20261229/`。このディレクトリの`run_matrix.py`、`analyze.py`、`check_results.py`、`results/run_metrics.csv`、`results/repeat_summary.csv`、`results/first_solve_true_residual.csv`、`results/restart_residual_and_cost.{pdf,png}`、`results/restart_memory.{pdf,png}`が再現資料である。源コードと入力のSHA、各binaryのSHAはCSVと個別JSONに記録した。

再現例（repository rootで実行）：

```bash
python3 configure.py --prob=nrfld_advect_radiation_pulse --eos=adiabatic -nrmgfld -hdf5 -h5double -mpi --hdf5_path=/usr/lib/x86_64-linux-gnu/hdf5/openmpi
make -j10
python3 tst/nrfld_validation/wor245_auto_restart/run_matrix.py --case thin01 --policy sticky20to50_500 --tlim 0.0001 --repeat 13 --trace
python3 tst/nrfld_validation/wor245_auto_restart/analyze.py
python3 tst/nrfld_validation/wor245_auto_restart/check_results.py
```
