# NR-FLD Schur solver と前処理の組み合わせ（2026-12-03）

実験ブランチ: `exp/wor199-lis-mpi-20261130`。WOR-114 の論文用ソースには触れていない。PR は関連タスクの完了後に作成する。**この文書の既定MGとLis前処理メソッドは記録時点の構成。現在の構成は[更新レポート](nrfld_native_solver_default_20261203.html)を参照。**

## 構成

`linearMGDriver` は Newton–Schur 行列の係数、境界、MG 階層、補正の受け渡しを管理する。`SchurLinearSolver` は一回の線形 solve を表す抽象基底で、`MGSchurLinearSolver`、`NativeFGMRESSchurLinearSolver`、`UniformPCGSchurLinearSolver`、`LisSchurLinearSolver` が派生する。Krylov solver は `SchurPreconditioner` を所有する。こちらの派生は `IdentitySchurPreconditioner`、`JacobiSchurPreconditioner`、`MGSchurPreconditioner`、Lis 内蔵前処理の adapter である。

```text
NewtonRaphsonDriver
  └─ linearMGDriver (Schur 系の状態・境界・MG 階層)
       └─ SchurLinearSolver (線形 solve の基底)
            ├─ MGSchurLinearSolver
            ├─ NativeFGMRESSchurLinearSolver ─┐
            ├─ UniformPCGSchurLinearSolver      ├─ SchurPreconditioner (前処理の基底)
            └─ LisSchurLinearSolver ───────────┘    ├─ Identity
                                                   ├─ Jacobi
                                                   ├─ MG V-cycle
                                                   └─ Lis built-in (CSR)
```

FGMRES の MG 固定 lambda を除き、`ApplyNative` から前処理を実行する。Lis も同じ選択オブジェクトから `LisType` と登録処理を取得する。MG は一つの具体的な前処理であり、前処理の基底やsolverの基底ではない。既定の `linear_solver=mg` は独立した MG 線形 solver として維持する。既存のMG階層と境界はdriver内に残り、数値ループを一度に移さないことで既定挙動を保つ。

後続の階層準備整理では、solverの `RequiresMultigrid()` と診断フラグで、MG source/係数の転送、階層構築、Galerkin階層更新を実行するか決める。直接MG solverとMG前処理は準備を行い、Identity/Jacobi/Lis内蔵前処理は通常省く。MG行列を参照する係数・handoff診断を有効にした場合は準備を維持する。MeshBlockの補正境界とSchur作用はこの分岐の外にある。

さらにMGなしの場合はroot MG、MG専用境界バッファ、MG各level配列を生成せず、MeshBlockごとに補正後平滑化の作業配列だけを持つ。したがって**MGの反復・前処理・階層を一切実行しない**組み合わせが可能。既存の `MultigridDriver` / `linearMG` 型はdriverとMeshBlockの参照を運ぶため残るが、flat storageでは `nlevel_=0`、`mgroot_` とMG境界オブジェクトはnull。MGを使う構成では従来の割当と制約を維持する。

`nrfld/linear_preconditioner` は自前FGMRESとLisに共通の選択キー。省略時、自前FGMRESは従来どおり `mg_vcycle`、Lisは従来の `lis_preconditioner` を使う。両キーを明示して矛盾した場合は設定エラーとする。`mg` と `uniform_pcg` solverにこのキーを指定した場合もエラー。Lis USER は `none/jacobi/mg_vcycle`、CSR は `none/jacobi/ilu/ilut/iluc/ssor/saamg`。Lis は引き続き optional dependency。自前FGMRESの `none/jacobi/mg_vcycle` が動作する。

この分割は PETSc の [KSP/PC](https://petsc.org/main/manual/ksp/) と [shell preconditioner](https://petsc.org/main/manualpages/PC/PCShellSetApply/) と同じ責務の境界を参考にした。ただし公開APIは NR-FLD の Schur 系に限定する。可変MG前処理では FGMRES を標準とし、Lis GMRES/BiCGSTAB+MG の既存の制限も維持する。

## 小規模検証

uniform Test C、64×32×32 セル、2 MPI rank、4 cycle、相対残差目標 1e-8。値は4 solveの最大 true relative residual。Lis 秒は4 solve の `seconds` 合計であり、全実行時間ではない。native の時間はこのログ形式では線形solve単位に分離していないため未記載。

| solver | preconditioner | 各solveの反復数 | 最大真相対残差 | Lis solve秒合計 | 結果 |
|---|---|---:|---:|---:|---|
| native FGMRES | MG V-cycle | 5,5,5,5 | 5.88e-10 | — | 完走 |
| native FGMRES | Jacobi | 18,18,18,18 | 7.24e-9 | — | 完走 |
| native FGMRES | none | 18,17,17,16 | 9.83e-9 | — | 完走 |
| Lis FGMRES USER | MG V-cycle | 5,5,5,5 | 5.88e-10 | 0.401 | 完走 |
| Lis FGMRES USER | Jacobi | 18,18,18,18 | 7.24e-9 | 0.223 | 完走 |

この表は構造変更の機能確認であり、新しい性能順位の根拠にはしない。各結果の生ログは `/tmp/wor199-composition-{native_mg,native_jacobi,native_none,lis_mg,lis_jacobi}/run.log`。

追加回帰: 8 rank・65,536セル・4 cycleでは、Lis USER+MG が `5,5,5,5`、CSR+none が `18,17,17,16`。構造変更前のログと各solveの反復数および真相対残差が完全一致（最大絶対差0）。adaptive AMR・2 rank・3 cycleでは自前FGMRESとLis USERのMG/Jacobi組み合わせがいずれも完走した。Jacobiの最終solveは両backendとも21反復、真相対残差は約9.25e-9。LisなしMPIビルドは成功し、既定MG、自前FGMRESの既定MG前処理とJacobiが4 cycle完走。Lis指定は終了コード1と明示エラー。共通/旧Lis前処理キーの矛盾も終了コード1で拒否した。

## 残る境界

`linearMGDriver` はまだ既存の数値ループを持つため、派生 solver は算法へのadapterである。Schur matrix-free作用と分散ベクトル演算をdriverから独立したcontextへ抜き出すことは可能だが、MPI/AMR境界の同値性を確認しながら段階的に行う。MGなし構成でも継承元driverの小さな管理配列・MPI communicatorは残る。`uniform_pcg` は単一MeshBlock向けのまま維持し、汎用前処理対象にはしない。

## 20 cycleの階層準備A/B

uniform Test C、64×32×32セル、2 MPI rank、20 cycle。階層準備を常に行う直前バイナリと、必要なときだけ行う新バイナリを同じ入力で交互に2回ずつ実行した。時間はMPI起動を含む全実行の中央値、RSSはrank最大値の中央値（KiB）。再現ランナーと全16 runの生データは `tst/nrfld_solver_poc/wor199_hierarchy_benchmark.py` と `wor199_hierarchy_20cycle_20261203.csv`。

| solver / 前処理 | 準備前 秒 | 準備後 秒 | 準備前 RSS KiB | 準備後 RSS KiB | 総線形反復数 | 最大真相対残差 |
|---|---:|---:|---:|---:|---:|---:|
| native FGMRES / MG | 8.320 | 8.483 | 233876 | 233966 | 100 | 5.88e-10 |
| native FGMRES / Jacobi | 9.891 | 9.990 | 233470 | 228778 | 360 | 7.24e-9 |
| Lis FGMRES USER / MG | 8.413 | 7.594 | 234808 | 234584 | 100 | 5.88e-10 |
| Lis FGMRES CSR / none | 6.832 | 6.636 | 239948 | 235372 | 257 | 9.83e-9 |

全構成で20 cycle完走し、各構成の総反復数とNewton最終L2は前後で文字列一致。4 cycleの各solveの線形残差も前後で一致。adaptive AMR・2 rank・3 cycleのnative/Lis Jacobiでも反復数、各solve線形残差、Newton最終L2が一致した。単一MeshBlock・1 rankのuniform-PCGは4 cycleで各8反復、反復残差とNewton最終L2が前後で一致した。MG行列を参照する係数・handoff診断を有効にしたFGMRES+Jacobiも `hierarchy_required=1` で完走。LisなしMPIビルドも成功し、既定MGとFGMRES+Jacobiが4 cycle完走した。非MGのrank RSSは約4.5 MiB小さい。ただし時間はMG経路にも大きな揺れがあり、2回ずつの測定から速度向上は主張しない。デフォルト変更や性能順位の判断には使わない。

XDではWOR-199の20ノードMHD試験 `353582` がP-test-aで待機中。2026-12-03 00:52 JST時点、短時間のP系/M系キューに20ノードの空きがなかった。キュー変更で開始が早まる根拠がないため維持した。既存の1/5/10ノードMHDと20ノードHD試験は完了済み。

## MGなしの3D格子形状ゲート

MGなしのsolver/preconditionerを選んだ場合、Newtonの「MeshBlockが論理立方体」制約を外し、`Multigrid` の立方体・2の累乗制約をflat storage経路では適用しない。MGあり構成の制約は変更しない。WOR-200で方向ごとの拡散係数を `dx1` 基準に正規化した。MGなし構成では **dx1、dx2、dx3が異なるuniform Cartesian格子**と1D・2Dにも対応する。非一様メッシュ生成、MGを用いる低次元・異方格子、低次元AMR/SMRはまだ対象外。

Test C、周期境界、2 MPI rank（PCGのみ1 rank）、4 cycle、目標相対残差1e-8。格子形状はMeshBlockの各方向セル数。すべて物理セル幅が等しくなる領域長に設定した。非周期の物理境界を持つ直方体MeshBlockはこのゲートでは未検証。

| MeshBlock | 全格子 | solver / 前処理 | 各solve反復数 | 最大相対残差 | 結果 |
|---|---|---|---:|---:|---|
| 12³ | 24×12×12 | native FGMRES / Jacobi | 10/10/10/10 | 6.87e-9 | 完走 |
| 12³ | 24×12×12 | native FGMRES / none | 10/10/10/10 | 8.00e-9 | 完走 |
| 12³ | 24×12×12 | Lis CSR / none | 10/10/10/10 | 8.00e-9 | 完走 |
| 12³ | 24×12×12 | Lis CSR / ILU | 8/8/8/8 | 1.43e-9 | 完走 |
| 12×8×8 | 24×16×16 | native FGMRES / Jacobi | 10/10/10/10 | 6.87e-9 | 完走 |
| 12×8×8 | 24×16×16 | Lis USER / Jacobi | 10/10/10/10 | 6.87e-9 | 完走 |
| 15×9×6 | 30×18×12 | native FGMRES / Jacobi | 11/11/11/11 | 6.52e-9 | 完走 |
| 15×9×6 | 30×18×12 | native FGMRES / none | 11/11/11/11 | 7.21e-9 | 完走 |
| 15×9×6 | 30×18×12 | Lis CSR / none | 11/11/11/11 | 7.21e-9 | 完走 |
| 15×9×6 | 30×18×12 | Lis CSR / ILU | 9/9/8/9/8/9 | 9.998e-9 | 完走（6 linear solves） |
| 15×9×6 | 30×18×12 | Lis USER / Jacobi | 11/11/11/11 | 6.52e-9 | 完走 |
| 15×9×6 | 15×9×6 | uniform-PCG / 内蔵Jacobi | 10/10/10/10 | 6.06e-11* | 完走 |

*PCGの値はログの再帰残差。native FGMRESとLisの値は独立真相対残差。全18ケース（上表以外の組み合わせを含む）の入力生成・実行スクリプトは `tst/nrfld_solver_poc/wor199_flat_grid_gate.py`、結果CSVは `wor199_flat_grid_gate_20261203.csv`。奇数格子のLis CSR+ILUは4 cycle完走したが、Newtonの追加反復により線形solveは6回になった。MG solverを15×9×6に指定した場合は従来どおり明示的に拒否。異方的セル幅のFGMRES+JacobiはWOR-200で対応した。既存8³ MeshBlockのnative Jacobi、Lis CSR+none、native MGはflat storage変更前後の各solve反復数・真残差・Newton最終L2が文字列一致。adaptive AMR・2 rank・3 cycleのnative/Lis Jacobiでも同じ項目が一致。8 rankのLis CSR+noneも変更前と完全一致。LisなしMPIビルドで奇数15×9×6のnative Jacobiとuniform-PCGが4 cycle完走し、Lis指定は明示エラー。

1D・2Dと異方的セル幅の進捗はWOR-194配下の [WOR-200](https://linear.app/work-on-fld/issue/WOR-200) と [別レポート](nrfld_dimension_geometry_20261203.html) に記録した。既知固有モードと2 MPI rankで、native FGMRES、Lis USER、Lis CSR+ILU、uniform-PCGを確認した。ゼロRHSの6ケースでも不要な線形solveを呼ばず4 cycle完走した。

### 奇数・直方体MeshBlockでの20 cycle継続

15×9×6セルのMeshBlock（全格子30×18×12、PCGのみ単一MeshBlock）、等しい物理セル幅で20 cycleまで延長した。実行時間の比較ではなく、格子形状変更後の継続性確認。

| solver / 前処理 | 線形solve数 | 総反復数 | 最大相対残差 | 最終Newton L2 | 結果 |
|---|---:|---:|---:|---:|---|
| native FGMRES / Jacobi | 20 | 220 | 6.52e-9 | 2.04e-12 | 完走 |
| native FGMRES / none | 20 | 196 | 8.01e-9 | 1.06e-12 | 完走 |
| Lis CSR / none | 20 | 196 | 8.01e-9 | 1.06e-12 | 完走 |
| Lis CSR / ILU | 23 | 189 | 9.998e-9 | 2.92e-12 | 完走、Newton追加反復あり |
| Lis USER / Jacobi | 20 | 220 | 6.52e-9 | 2.04e-12 | 完走 |
| uniform-PCG / 内蔵Jacobi | 20 | 202 | 9.90e-11* | 1.99e-14 | 完走 |

*PCGは再帰残差。全ケースで `FATAL ERROR` なし、cycle=20を確認した。Lis CSR+ILUのsolve数増加は格子制約由来の失敗ではないが、使用条件を評価する材料として残す。
