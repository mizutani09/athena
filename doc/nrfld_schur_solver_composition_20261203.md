# NR-FLD Schur solver と前処理の組み合わせ（2026-12-03）

実験ブランチ: `exp/wor199-lis-mpi-20261130`。WOR-114 の論文用ソースには触れていない。PR は関連タスクの完了後に作成する。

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

FGMRES の MG 固定 lambda を除き、`ApplyNative` から前処理を実行する。Lis も同じ選択オブジェクトから `LisType` と登録処理を取得する。MG は一つの具体的な前処理であり、前処理の基底やsolverの基底ではない。既定の `linear_solver=mg` は独立した MG 線形 solver として維持する。既存のMG階層と境界はdriver内に残り、数値ループを一度に移さないことで既定挙動を保つ。この段階では MG を使用しない場合も driver の MG 準備が走るため、非MG構成のメモリ節約はまだ限定的。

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

`linearMGDriver` はまだ既存の数値ループを持つため、派生 solver は算法へのadapterである。Schur matrix-free作用と分散ベクトル演算をdriverから独立したcontextへ抜き出すことは可能だが、MPI/AMR境界の同値性を確認しながら段階的に行う。MGを使わない場合のMG階層準備省略は、境界処理との依存を解いてから行う。既存の `uniform_pcg` は単一MeshBlock向けのまま維持し、汎用前処理対象にはしない。

XDではWOR-199の20ノードMHD試験 `353582` がP-test-aで待機中。2026-12-03 00:52 JST時点、短時間のP系/M系キューに20ノードの空きがなかった。キュー変更で開始が早まる根拠がないため維持した。既存の1/5/10ノードMHDと20ノードHD試験は完了済み。
