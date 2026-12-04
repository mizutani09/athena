# NR-FLD Newton–Schur線形solverのクラス構成（2026-12-03）

後続の前処理分離と検証結果は [Schur solver と前処理の組み合わせ](nrfld_schur_solver_composition_20261203.md) と [1D・2D・異方格子レポート](nrfld_dimension_geometry_20261203.html) を参照。この文書はsolver基底導入時の設計・検証記録。**現在の既定設定とLis adapter分離は[更新レポート](nrfld_native_solver_default_20261203.html)を参照。以下の「既定MG」は導入当時の記録。**

隔離ブランチ `exp/wor199-lis-mpi-20261130`。論文用WOR-114のbranch/worktree、既定solver、収束判定は変更しない。Lisはoptional dependencyを維持する。

## 方針

[PETScのKSP/PC/Mat設計](https://petsc.org/main/manual/ksp/)のように、線形反復、前処理、行列作用の責務を区別する。ただし本段階ではAthena++全体へ抽象APIを広げない。NR-FLDのNewton–Schur系について、**solver選択と一回の線形solve**だけを共通インターフェースにする。[PETScのshell matrix](https://petsc.org/main/manual/mat/)と同様、既存のmatrix-free作用を残す。CSRを必要とする前処理は明示的な実験経路とする。

```mermaid
classDiagram
  class SchurLinearSolver {
    <<abstract>>
    +Solve(linearMGDriver&, stage) CorrectionLocation
  }
  class MGSchurLinearSolver
  class NativeFGMRESSchurLinearSolver
  class UniformPCGSchurLinearSolver
  class LisSchurLinearSolver
  class linearMGDriver {
    -unique_ptr~SchurLinearSolver~ solver_
    +Solve(stage, dt)
    -SolveMG()
    -SolveFGMRES(stage)
    -SolveUniformPCG(stage)
    -SolveLisUser(stage)
  }
  class linearMG {
    MeshBlockごとのMG階層
  }
  SchurLinearSolver <|-- MGSchurLinearSolver
  SchurLinearSolver <|-- NativeFGMRESSchurLinearSolver
  SchurLinearSolver <|-- UniformPCGSchurLinearSolver
  SchurLinearSolver <|-- LisSchurLinearSolver
  linearMGDriver *-- SchurLinearSolver
  linearMGDriver o-- linearMG
```

`linearMG` はMeshBlockごとのMGデータと平滑化を担うので、solver基底を直接継承させない。`linearMGDriver` は全MeshBlockとMG階層を管理する既存の実行コンテキストとして残す。`MGSchurLinearSolver` が一回のMG solveを表す派生クラスで、FGMRES、PCG、Lisも同じ粒度の派生クラスにする。これにより「MGというMeshBlockデータ」と「MGを使う線形解法」を混同しない。

## 実行契約

1. Newtonが各MeshBlockのSchur係数/RHSを更新し、`linearMGDriver::Solve`を呼ぶ。
2. driverが係数・RHSを取り込み、従来どおり境界とMG階層を準備する。
3. `solver_->Solve(driver, stage)`が選択された算法を実行し、補正の保管先を返す。MGはMG階層、Krylov各経路はNewtonのMeshBlock配列に補正を置く。
4. driverがMG結果を必要な場合だけMeshBlockに取り出し、全solver共通の境界更新・後処理を実行する。
5. Newtonがgas補正、line search、非線形収束を判定する。

設定の意味は不変。`nrfld/linear_solver=mg` が既定。旧 `nrfld/uniform_pcg=true` は引き続き `uniform_pcg` へ正規化する。LisのUSER/CSR、method、preconditioner、AMR制限も従来のまま。ビルドにLisが無い場合、Lis派生クラスはコンパイルされず、Lisを選んだ入力は従来どおり明示エラーとなる。

## 実装の境界と次の整理

この変更では旧算法の数値ループを派生クラスへ大量移動しない。派生クラスは現在、既存の `linearMGDriver` 実装を呼ぶadapterである。大きな移動とsolver切替を同時に行うと、MG/AMR境界や収束判定の差の原因を追えなくなるため、まず選択・ライフサイクルの境界を固定した。その後、`SchurVectorOps` に所有セルのcompact/full配置と分散ベクトル演算を、`SchurStencil` に標準7点行と対角を抽出した。FGMRES、Lis USER、uniform-PCG、Jacobiが同じ行を用いる。境界同期は引き続きoperator側で行い、特殊なcoarse/fine面とflux-form診断は専用経路を保つ。次の段階では境界同期を含む `SchurOperator` の契約を定め、solver固有の作業領域を各派生クラスへ移せる。前処理はMG callback、Lis内蔵前処理、CSR組立という現行の選択を維持する。

後続変更で `RequiresMultigrid()` と診断フラグに応じて階層準備を条件化し、MGなしの場合はroot階層とMG専用境界バッファの生成も省いた。driverは依然として `MultigridDriver` を継承するため、管理用の小さな配列とcommunicatorは残る。これらを外すためだけの大規模な継承変更は、機能・性能の利点を示してから判断する。

## 回帰確認

同じ2rank・uniform Test C・4 cycleでMG、自前FGMRES、Lis USER+MG、Lis CSR+noneが全て完走し、各4 cycleのNewton収束を確認。`linear_solver`を省いた入力も既定MGで完走。adaptive AMR 2rank・3 cycleで自前FGMRESとLis USER+MGが完走。1rank・単一MeshBlockのuniform-PCGは8反復で収束し、旧 `uniform_pcg=true` 指定も同じ結果。LisなしMPIビルドは成功し、MGと自前FGMRESの4-cycle最終非線形L2はLis有効ビルドと文字列一致。LisなしビルドでLisを選ぶと終了コード1と明示エラー。実験結果はローカル短時間の機能回帰であり、大規模性能の再測定ではない。

さらに8rank・65,536セル・4 cycleの過去の実行ログと同条件で比較した。Lis CSR+noneは反復列`18,17,17,16`、Lis USER+MGは`5,5,5,5`でそれぞれ旧ログと一致し、各solveの独立真相対残差の差も0だった。この比較はsolver分岐の整理によって少なくともこれらの数値経路が変わっていないことを示す。

PRは関連タスクが一通り完了してから作成する。
