# NR-FLD線形solverの現状設計（2026-12-02）

> この文書は12月2日時点の構成。12月3日にsolver選択を抽象クラスへ移した。
> [現在のクラス構成](nrfld_schur_solver_class_structure_20261203.md)を参照。

対象は隔離ブランチ `exp/wor199-lis-mpi-20261130` の `fbfaa9e0c`。WOR-196の小規模PoCと実際のAthena++経路を区別して記す。WOR-114論文用ソースには変更を加えていない。

## 1. 呼び出しの流れ

```mermaid
flowchart TD
  A[main: HD/MHDの陽的RK段階] --> B[必要なら重力MG]
  B --> C[opacityを更新し固定]
  C --> D[NewtonRaphsonDriver::Solve_general]
  D --> E[各MeshBlockのNRFLDが係数14個とSchur RHSを更新]
  E --> F[linearMGDriver::Solve: 係数を取り込みMG階層を準備]
  F --> G{nrfld/linear_solver}
  G -->|mg| H[既存MG]
  G -->|fgmres| I[自前FGMRES + MG]
  G -->|uniform_pcg| J[uniform限定PCG]
  G -->|lis_user| K[Lisブリッジ]
  K --> L{lis_matrix_format}
  L -->|user| M[matrix-free + none/Jacobi/既存MG]
  L -->|csr| N[uniform周期3Dの7点CSR + Lis内蔵前処理]
  H --> O[放射補正をNewtonへ返す]
  I --> O
  J --> O
  M --> O
  N --> O
  O --> P[Newtonのgas補正、line search、非線形残差判定]
```

`main.cpp` は陽的HD/MHD更新後にopacityを更新し、全hydro timestepに対して一度 `NewtonRaphsonDriver::Solve_general` を呼ぶ。Newtonは各反復の最初に係数タスクを実行し、補正をゼロにして `linearMGDriver::Solve` を呼ぶ。linearMGDriverが返すのは放射エネルギーの線形補正であり、Newton側がgas補正とline search、非線形収束・失敗処理を管理する。線形solverの残差が小さいだけではNewtonの受理にならない。

## 2. 解く線形系

各MeshBlockの `NRFLD::CalculateCoefficients` がgas/radiationの2変数Newton系から**局所gas補正を消去**して、放射補正だけのSchur系 `A δEᵣ = b` を作る。`NewtonRaphson::coeff_` に7点拡散係数7個（`*F`）と局所結合・drift係数7個（`*S`）、`src_` にSchur RHSを保持する。各行では `*F` に `dt/dx²` を掛け、`*S` はそのまま足す。driftが有効なら非対称になり得る。gas補正はこの放射補正を得てからNewton側で復元する。

`NewtonRaphson` と `linearMG` はMeshBlockごとのデータ保持役、`NewtonRaphsonDriver` と `linearMGDriver` は全MeshBlock・MPIの実行制御役。線形未知数は各rankが所有するMeshBlockの**active cellのみ**。ghostは未知数ベクトルに含めず、`LinearMGBoundaryTaskList` が作用前に埋める。

## 3. solverと前処理の位置

| 選択 | ベクトルと行列作用 | 前処理 | 適用範囲 |
|---|---|---|---|
| `linear_solver=mg` | linearMGの階層配列 | MG自身 | 従来経路・既定 |
| `linear_solver=fgmres` | MeshBlock別 `AthenaArray`、既存境界タスク、7点作用 | 同じMGのV-cycle | 可変前処理に対応する自前経路 |
| `linear_solver=uniform_pcg` | uniform専用 | 専用経路 | 対称正定値の仮定が必要 |
| `linear_solver=lis_user`, `lis_matrix_format=user` | owned cellをrank-local Lis vectorへpacking。Lis USER callbackから境界交換と7点作用 | none、対角Jacobi、既存MG V-cycle | Lis有効ビルド。AMRは明示フラグ |
| `linear_solver=lis_user`, `lis_matrix_format=csr` | Newton更新ごとに7点行を組立。matrix-free作用と照合 | none、Jacobi、ILU、ILUT、ILUC、SSOR、SA-AMG | uniform・周期・3Dのみ |

MGをLisの前処理にする場合は、callbackがLisの右辺をlinearMG階層へ詰め、指定回数V-cycleを実行し、補正をLisへ戻す。一般にはMGの応答が変わり得るためLis FGMRESと組み合わせる。Lis GMRES/BiCGSTAB+MGは固定動作に関する条件を満たし、実験フラグを明示した場合だけ許す。

Lisはコンパイル時に `NRFLD_LIS_SERIAL` または `NRFLD_LIS_MPI` を指定し、実行時にも `linear_solver=lis_user` を選んで初めて使う。Lisなしのビルドは従来どおり通る。Lisオブジェクトは**一回の線形solveで作成・破棄**する。MPIの初期化・終了はAthena++が所有する。

## 4. 現時点の「interface」の実態

WOR-196の `LinearOperator / VectorOps / Preconditioner` は [`nrfld_solver_poc.cpp`](../tst/nrfld_solver_poc/nrfld_solver_poc.cpp) に定義した**独立PoCの契約**である。Athena++本体に共通の抽象クラスやsolver registryとして移植してはいない。実系では `linearMGDriver` がsolver選択を持ち、自前FGMRESは内部のlambda、LisはUSER/MG callbackで接続する。

この配置は既存のNewton・MG・境界処理を変えずにsolver比較するための最小実装だが、7点作用が自前FGMRES、Lis USER、CSR組立で重複する。CSR経路は毎Newton更新で監査ベクトルを使い、既存matrix-free作用との差が1e-10を超えれば停止する。今後共通化するなら、まずSchur作用とowned vector操作を小さな実系adapterに切り出し、既存の境界タスクとMG階層をそのまま呼ぶ形が自然。Athena++全体の汎用solverライブラリへ広げる必要はない。

## 5. 現在の費用・制限

- `linearMGDriver::Solve` はどのKrylov経路でも係数を取り込み、MG階層を準備してから分岐する。CSR+ILU/SSORのようにMGを前処理に使わない場合にも、この準備費用が残る。Lis側でも毎solve、matrix・vector・solverを生成し、CSRなら行列組立を繰り返す。
- USERのmatrix-free作用は既存のMPI ghost交換・AMR境界処理を使う。CSRはその境界規則を一般には行へ展開できないため、uniform periodic 3Dへ限定した。AMR/collapseへCSR結果をそのまま外挿しない。
- Lis solverの終了statusと、Athena++ matrix-free作用で計算し直した真相対残差の**両方**を確認する。`LIS_MAXITER`やbreakdown、真残差未達はNewtonへ補正を返さず失敗として記録する。
- 8rankの小さいTest Cでは各種前処理が通ったが、112rank・367万セルの周期問題ではnone/ILU/SSORが300反復で未達。MGの粗格子補正がこの問題で効いている。

現在の前処理結果は[HTML要約](nrfld_lis_real_schur_preconditioners_20261202.html)と[詳細](nrfld_lis_real_schur_preconditioners_20261202.md)。
