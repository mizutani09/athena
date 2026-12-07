# WOR-199: MG以外の前処理を実NR-FLD Schur系で比較

## 実験条件と実装範囲

隔離ブランチ `exp/wor199-lis-mpi-20261130` の `bc0ec04eb`。Lis 2.1.26、8 MPI ranks、uniform periodic 64×32×32 = 65,536セル、8³ MeshBlock、4 cycle、相対真残差目標 1e-8、FGMRES restart 30 / max 300。入力は [`athinput.wor199_real_schur_pc_uniform_64x32x32`](../tst/nrfld_solver_poc/athinput.wor199_real_schur_pc_uniform_64x32x32)。各値は単回ローカル測定であり、性能の順位を確定するものではない。

既存のLis USER経路は行列を組み立てず、none/Jacobi/既存MG V-cycleを扱う。今回の**opt-in CSR経路**はuniform periodic 3Dの7点Schur係数を各Newton更新で組み立て、none/Jacobi/ILU(k=0)/ILUT/ILUC/SSOR/SA-AMGを扱う。CSRへの全行挿入後、各更新でLis `matvec` とAthena++ matrix-free作用を決定的なベクトルで照合し、最大相対差が1e-10を超えれば停止する。ILU監査追試とSA-AMG、BiCGSTAB組合せでは全更新の差が0だった。AMR/SMR、非周期境界、collapseにはCSRを通さない。MGのdefaultと既存FGMRES収束判定は変更していない。

## 4-cycle単回ローカル比較

「時間」は4 cycleに現れた**全線形solveのLis setup + solve**のrank最大時間の和。CSR組立はsetupに含む。Newton数が異なるため線形solve数も表示する。アプリ全体のwallではない。RSSはrank最大値でありノード合計ではない。全行がcycle limitで終了し、全Newton solveが収束、全線形solveの独立真残差が1e-8以下だった。

| Krylov | 行列 | 前処理 | 線形solve | 総反復 | setup+solve (s) | CSR組立 (s) | 最大真残差 | rank最大RSS (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| FGMRES | USER | none | 4 | 68 | 0.103 | — | 9.83e-9 | 94.6 |
| FGMRES | USER | Jacobi | 4 | 72 | 0.109 | — | 7.24e-9 | 94.4 |
| FGMRES | USER | MG V-cycle | 4 | 20 | 0.253 | — | 5.87e-10 | 94.6 |
| FGMRES | CSR | none | 4 | 68 | 0.086 | 0.041 | 9.83e-9 | 97.2 |
| FGMRES | CSR | Jacobi | 4 | 72 | 0.084 | 0.035 | 7.24e-9 | 97.0 |
| FGMRES | CSR | ILU(0) | 6 | 94 | 0.177 | 0.052 | 9.63e-9 | 98.7 |
| FGMRES | CSR | SSOR | 5 | 80 | 0.110 | 0.047 | 9.73e-9 | 97.7 |
| FGMRES | CSR | ILUT | 8 | 124 | 0.280 | 0.069 | 5.90e-9 | 98.9 |
| FGMRES | CSR | ILUC | 6 | 94 | 0.188 | 0.053 | 9.60e-9 | 98.8 |
| FGMRES | CSR | SA-AMG | 4 | 24 | 0.244 | 0.041 | 7.06e-10 | 103.9 |
| BiCGSTAB | CSR | ILU(0) | 8 | 69 | 0.216 | 0.081 | 7.50e-9 | 95.1 |
| BiCGSTAB | CSR | SSOR | 8 | 72 | 0.154 | 0.077 | 7.96e-9 | 94.7 |
| BiCGSTAB | CSR | SA-AMG | 4 | 12 | 0.262 | 0.039 | 3.13e-9 | 105.6 |

CSV: [`wor199_real_schur_pc_local8.csv`](../tst/nrfld_solver_poc/wor199_real_schur_pc_local8.csv)。FGMRES/CSRの最初のnone/Jacobi/ILU/SSOR/ILUT/ILUC測定はoperator audit実装前のバイナリで、後続のILU監査追試（6/6 solve、gap=0）で同じ行作用を確認した。上表のSA-AMGとBiCGSTABは監査後に測定した。USERとCSRのnone/Jacobiは同じ反復数と真残差を得たが、実行時間はこの短い単回試験のばらつきに留意する。

## 解釈と制限

- この問題では強い前処理ほど総時間が短いわけではない。MGはFGMRESの総反復を68→20、SA-AMGは68→24に減らしたが、各反復とセットアップが高い。SA-AMGはMGとほぼ同じ時間で約9 MiB/rank多い。ILU系は線形solveを1回だけ見ると効いても、非線形Newton反復が増え、総時間で不利になった。
- CSR none/JacobiはUSERよりこの測定で短い。LisのCSR matvecがmatrix-free callbackの通信・packing費用を避けた可能性があるが、十分な反復測定なしに高速化と断定しない。CSR組立は各Newton更新で必須であり、AMRや物理境界へそのまま拡張できない。
- BiCGSTAB+SA-AMGは総反復12で最少だが、setup+solveは0.262秒でFGMRES+SA-AMGの0.244秒より長い。BiCGSTAB+ILU/SSORは8線形solveとなった。Krylov反復数だけで採否を決めない。
- SA-AMG有効LisのFortran `count_time` は、Open MPIの初回 `MPI_Wtime()=0` を未開始とみなして停止した。Athena++側のopt-in SA-AMG経路で先に時計を初期化して再実行すると完走した。標準LisビルドでSA-AMGは無効であり、無効な場合はidentityに落とさず明示エラーにする。
- Lis 2.1.26 [User Guide](https://www.ssisc.org/lis/lis-ug-en.pdf) と[実装ソース](https://github.com/anishida/lis/tree/2.1.26)に沿い、行アクセスが必要な前処理はCSRに限定した。AMR/collapseでMG以外を試す次段階は、行列組立を無理に一般化する前に、USERで使える安価なblock/diagonal近似を検討する。

## XD2000の112rank周期3D pilot

同じ隔離ソース `6ac3706be`、1ノード112 ranks、32³セル/rank（全3,670,016セル）、FGMRES restart 30/max 300、真残差目標1e-8。これは既存の性能用smooth ideal EOS周期3D proxyで、上のTest Cより難しい線形系。ジョブ353681–353683の最初の線形solveは全て上限に達した。CSR監査差は0であり、行列組立の不一致が原因ではない。

| 前処理 | 301反復後の真相対残差 | solve時間 (s) | CSR組立 (s) | rank最大RSS (KiB) | 判定 |
|---|---:|---:|---:|---:|---|
| none | 2.12e-4 | 0.318 | 0.052 | 385,932 | MAXITER |
| ILU(0) | 1.98e-6 | 0.679 | 0.057 | 388,332 | MAXITER |
| SSOR | 1.86e-6 | 0.423 | 0.052 | 391,876 | MAXITER |

生データの集計は [`wor199_xd_csr_pc_112r_20261202.csv`](../tst/nrfld_solver_poc/wor199_xd_csr_pc_112r_20261202.csv)。ILU/SSORはnoneより残差を下げたが、目標に届かず、各反復も高い。これはMGと粗格子補正を外すことの強い制限を示す。ここからAMR/collapseの前処理を置き換える判断はしない。BiCGSTAB+ILU/SSORの1-cycle pilotと、SA-AMG有効ビルドによる規模試験を追加している。

## SA-AMGとMGを同じ周期3Dで比較

SA-AMG有効Lisビルドを使い、周期HD proxyの64³セル、8 ranks、32³セル/rank、1 cycle、2線形solveを測定した。入力は [`athinput.nrfld_lis_performance_ideal_64`](../inputs/radiation/athinput.nrfld_lis_performance_ideal_64)に `meshblock/nx1,nx2,nx3=32`、`mesh/x1max,x2max,x3max=2`、`time/nlim=1`、および対応するLis前処理設定を加えた。全行で独立真相対残差≤1e-8、CSR作用監査差0、cycle limit終了。比較は同じSA-AMG有効バイナリ内で行った。

| solver / 前処理 | 総反復 | setup+solve (s) | rank最大RSS (MiB) | 最大真残差 |
|---|---:|---:|---:|---:|
| FGMRES + 既存MG (USER) | 19 | 0.206 | 119.9 | 4.70e-9 |
| FGMRES + SA-AMG (CSR) | 138 | 1.672 | 143.4 | 1.00e-8 |
| BiCGSTAB + SA-AMG (CSR) | 58 | 1.351 | 141.1 | 9.96e-9 |

CSV: [`wor199_periodic8_saamg_mg_20261202.csv`](../tst/nrfld_solver_poc/wor199_periodic8_saamg_mg_20261202.csv)。この周期問題ではSA-AMGの粗格子補正は既存MGほど効かず、BiCGSTABに変えてもMGの約6.5倍のsetup+solve時間になる。Test CのSA-AMG約0.244秒 vs MG約0.253秒という近さは一般化できない。大規模問題の前処理候補を選ぶ際は、問題ごとの収束性を先に確認する。

論文用WOR-114のbranch/worktreeは変更していない。PRは関連タスクの検証が一通り終わるまで作成しない。
