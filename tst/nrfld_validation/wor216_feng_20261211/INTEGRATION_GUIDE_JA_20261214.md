# WOR-216：粗細境界の補間を理解し、統合候補を選ぶための資料

**現時点の判断：publication solverは維持する。次に統合を検討する候補は「粗側接線補間＋ガード付き法線二次補間」だが、現行の実験コードをそのまま取り込まない。** 面の選択を初期化前に記録する欠陥が実測で確認されている。これを修正し、restart・regrid・並列実行・残差/Jvの回帰試験を通した後に、著者が採否を判断する。

この資料は論文採用値の変更提案ではない。固定publication sourceはcommit `54494e9ee31c8abf87e2a7b9429748516383dd5d`、`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`。今回の主比較binaryは独立した実験source commit `cbe2bb3bd59b38fb507e9826b74b58d5420aa72b`、`src` tree `2cff2328b59e404ff05cef3a5ff4de0ab3f9cffc` から作り、結果と診断をbranch `codex/wor216-guard-highorder-validation-20261214` に整理した。

## 1. 何を補間しているのか

粗いセルと細かいセルの境界で、輻射エネルギー `Er` の勾配から拡散fluxを計算する。粗いセルの幅を `2h`、細かいセルの幅を `h` とすると、境界の位置に両者のセル中心は等距離ではない。さらに三次元では、粗い一つの面に細かい **4つのsubface** が対応する。

```text
法線方向（xの例）
      幅 2h                          幅 h        幅 h
  [粗 C]  ────────────── |境界| ──── [細 F0] ──── [細 F1]
                         ↑ 4つのfine subfaceに別々のflux

接線方向（y,z）
  C は粗い面の中心にある値。各subfaceの位置に合わせた粗側の値 C_t が必要。
```

**接線方向の補間**は、粗い面の中心値 `C` からsubface位置の値 `C_t` を推定する操作。現行法は細側の隣接セルの差で接線勾配を推定し、負の値を作らないよう同一粗面の4つの補正を縮める。粗側接線候補は、粗い格子の隣接セルから接線勾配を求める。これはFeng et al. (2018) のlittle-Πに近い考え方だが、我々の三次元式は独自の拡張であり、原論文と同一の離散operatorではない。中心差分には負の係数が入る。

**法線方向の補間**は、境界を横切る方向の勾配を推定するため、細側のghost値 `G` を作る操作。代表的な式は次のとおり（`C_t` は接線位置に合わせた粗側値）。

| 方法 | 細側ghost値 `G` | 意味 |
|---|---|---|
| 現行の線形 | `(F0 + 2 C_t)/3` | 距離に合わせた二点勾配。正の `F0,C_t` から正の `G` を作る。 |
| 法線二次 | `0.75 F0 + 0.5 C_t - 0.25 F1` | 二つ目の細セルも使い、滑らかな分布の曲がりを表現する。`F1` の係数が負。 |
| ガード付き法線二次 | 通常は上の二次、危険なら現行線形 | 試験条件は `G` が有限かつ `G ≥ 0.1 min(F0,C_t)`、`F0,C_t>0`。面ごとの選択を時間step中固定する。 |

法線二次は、**正のセル値から負のghost値を作り得る**。例えば `F0=C_t=0.01, F1=1` なら `G=-0.2375`。これは更新後の物理セルが直ちに負になるという意味ではないが、非線形FLD solverでは実際に停止要因になった。ガードの10%閾値は実験用であり、最適化された物理定数ではない。

**保存性と精度は別物。** どの方法でも、各fine subfaceのfluxを粗側へ面積和として戻す限り、界面の流入量と流出量は打ち消せる。fluxが保存的でも、そのflux自体の勾配推定が不正確なら解に誤差が残る。FengのFAS用mass correctionを既存の共通face fluxへ重ねて適用してはいけない。

## 2. どの方法が実測でよかったか

対象は三次元周期単位立方体、中央 `[0.25,0.75]^3` を1段細分化した固定SMR、8³-cell MeshBlock、正のGaussian輻射pulse、可変flux limiter、中央/外側の密度比10。12回の固定step `dt=2.5e-8` で `t=3e-7` まで計算し、Newton/FGMRES tolerance はともに `1e-10`。`post_schur_smooth=0` は全方式共通の**診断用設定**で、publication defaultとは異なる。気体運動・熱交換・輻射力を切ったradiation-only問題である。

誤差は、同じ時刻のuniform 256³数値解を各SMRセルへ**保守的に体積平均**して比較したvolume-weighted `Er` 誤差。初期 `Er` のセル平均はroot 128³のSMRとuniform 256³で最大 `5.42e-20` まで一致した。uniform 256³は解析解ではない。

| 基底/最細 | 方法 | L1 | L2 | L∞ | 12 stepのFGMRES総数 |
|---|---|---:|---:|---:|---:|
| 64³/128³ | 現行 | 8.20234e-8 | 6.85308e-7 | 3.99801e-5 | 126 |
| 64³/128³ | ガード二次 | 8.13722e-8 | 6.85196e-7 | 3.99801e-5 | 121 |
| 64³/128³ | 初回cacheを避ける診断ガード | 8.13390e-8 | 6.85190e-7 | 3.99801e-5 | 120 |
| 128³/256³ | 現行 | 1.03684e-9 | 1.33598e-8 | 5.42067e-7 | 168 |
| 128³/256³ | **ガード二次** | **6.67034e-10** | **9.11427e-9** | **4.29839e-7** | 146 |
| 128³/256³ | **初回cacheを避ける診断ガード** | **6.68006e-10** | **8.91068e-9** | **4.20803e-7** | 149 |
| 128³/256³ | 法線三次 | 6.71278e-10 | 9.21919e-9 | 4.32569e-7 | 132 |
| 128³/256³ | 直接face勾配 | 6.75578e-10 | 9.33546e-9 | 4.36610e-7 | 132 |
| 128³/256³ | literal point QIF Π | 6.79270e-10 | 9.39581e-9 | 4.39019e-7 | 144 |

基底128³では、元のガード二次のL1/L2/L∞は現行より **35.7/31.8/20.7%** 小さい。他の高次法とのL1差は約0.6～1.8%で、複雑な広いstencilを採用する根拠には弱い。全5方式が12/12 step収束し、`Er>0`、energy drift約 `5e-16`、true linear residual `<1e-10`、retryなし。FGMRES総数は計算量の手掛かりだが、1 iterationの費用や測定時のI/Oを揃えた性能比較ではない。

**元のガードの数値には初回cache欠陥が含まれる。** 初期化前のcache登録を避ける診断runを112 ranks（job 364343）と元と同じ224 ranks・2 nodes（job 364594）で行うと、両診断結果は最終Erの体積L1 `9.11e-25` まで一致した。元と224-rank診断の最終Erの体積L1差は `3.89e-11`。診断runのL1は現行比 **35.6%減** で、高次候補中の最小という順位は変わらない。診断runは根本修正ではなく、統合するには面選択cacheの寿命管理を作り直す必要がある。

**参照解による見かけの差に注意。** 基底64³ガード二次のL1はuniform 128³を参照すると `1.77578e-9`、uniform 256³を参照すると `8.13722e-8`。前者は両者の最細セル幅が同じなので非常に近い。後者にはuniform 128³自身の離散化誤差が強く入る。64→128の2点だけから「7次精度」と読むのは誤りで、滑らかなFourier問題など別の収束試験が必要。

**SMRを使う価値は問題の局在性で決まる。** 今回はpulseの中心に細分化領域を置いたため、基底128³のSMRは約393万cell（uniform 256³の23.4%）で、uniform 128³の約209万cellよりuniform 256³参照にかなり近い。一方、全域に広がる滑らかなcosine問題では粗い外側の誤差が支配し、同じ粗格子幅のuniformよりSMRが大きく改善するとは限らない。界面補間だけを高次にしても、外側7/8の体積の粗さは消えない。

## 3. 正値性・結合・restartで判断が変わる

幅0.02と0.04、界面・角・辺を含む32個の鋭いGaussian配置では、無条件の法線二次は **1/32** しか完走せず、負のghostが原因だった。ガード二次は **32/32** 完走し、正値性と保存性を保った。幅0.04ではガードの誤差は現行の中央値約0.665倍だった。一方、ガードを使わない単純な粗側接線補間も鋭いpulseで負のghostを作った。

ガード試作は、radiation-onlyとgas–radiation coupledの両方で、静的SMR・動的regrid各12 stepを完走した。適応格子は途中で960→512 MeshBlockへ実際に縮小し、保存量のdriftは丸め誤差程度だった。ただし**restart再現性の欠陥**がある。固定SMRで直接計算とcycle-4 restartの最終場は最大 `2.1654e-8` 異なる。現行法は完全一致した。静的格子の最初のface選択で粗側参照値が未初期化のゼロのままcacheされることを追跡し、初期化前の記録を避ける診断操作で差が完全に消えた。診断操作は正式な修正ではない。元の224-rank計算と診断用224-rank計算は全セルの初期HDFが完全一致し、いずれも12/12 step収束、`Er>0`、retryなし、真の線形残差 `<1e-10` だった。

## 4. 統合候補の判定

| 候補 | 良かった点 | 決め手となる制約 | 判断 |
|---|---|---|---|
| 現行の保存的線形法 | 既定として実績があり、restart対照は完全一致。鋭いpulseも安定。 | 滑らかな界面付近で法線flux誤差が残る。 | **publication solverは維持** |
| 粗側接線のみ（little-Π型） | 二次収束の独立Helmholtz対照、単純な局所式。 | 変係数FLDでは改善が小さい例が多く、負の重みで鋭いpulseが失敗。専有4-nodeの3回測定でも現行より高速とは示せない。 | 単独統合は勧めない |
| **粗側接線＋ガード法線二次** | 滑らかな問題で誤差低下、鋭い32配置で完走、結合/regridも完走。 | 初回face-mask cache欠陥、OpenMP安全性、Jv不一致の未解決箇所。 | **次の統合候補。ただし修正と回帰試験が先** |
| 無条件の法線二次 | 滑らかな場で精度が上がる。 | 負のghostによる多数の実失敗。 | 不採用 |
| 法線三次・直接face・literal QIF Π | このGaussianではガードとほぼ同精度。三次/直接faceはFGMRESが少ない例あり。 | より広い/負のstencil、鋭いfront・結合・restartの保証不足。QIF Πはpoint-value式をcell averageへ適用した実験対照。 | 現時点では採用根拠不足 |
| QIF Λ | 一部滑らかな対照で改善。 | 密度比10の3D Gaussianで初回Newton失敗、比100で204 Newton/1152 FGMRES。 | 不採用 |
| 非負重みの一方向粗側接線 | ghost重みの非負性が明快。 | 実FLDで精度・収束・速度が悪化し、既存の界面momentとの整合も悪い。 | 不採用 |

## 5. 別チャットの統合担当へ渡す実装条件

1. **実験branchを丸ごとcherry-pickしない。** ここには診断用環境変数、未完成のface選択cache、検証専用stencilが共存する。production defaultと論文の採用Figureを変える判断は別に行う。
2. 面ごとの高次/低次選択は、fine stateとcoarse referenceの両方が初期化された後に行う。`static std::map<(MeshBlock*,face,k,j,i),bool>` を使った現在の寿命管理を置き換え、MeshBlock所有の状態または明示的なstepスコープにし、retry・restart・regridで決定的に更新する。OpenMPで競合しないこと。
3. 物理残差、共通fine-face flux、Jacobian-vector action、MG前処理が同じ面選択を参照する。凍結係数のfinite-difference Jv比較を再実施する。現在、粗細界面のglobal Jv相対差 `5.339e-7` は現行/ガード共通で残っており、原因の切り分けが必要。
4. 高次候補でfallbackが発動した面数・位置をログへ記録する。強い勾配、低い背景Er、opacity contrast、混合flux limiter、各軸向き、corner/edge、MPI分割を含める。
5. 定数保持、体積重み付き保存、face-flux相殺、正値性、Newton/FGMRES収束、再起動の完全再現性、静的/動的格子一致、OpenMP並列を回帰試験する。gas coupling、thermal wave、AMR regridを含める。厳しいcollapse checkpointでの短時間restartは未実施。
6. 計測は同一binary、入力、node占有、MPI配置で反復測定する。今回のroot128テストは各方式1回で、I/O込みwall timeから速度順位を付けない。

**実装上の入口：** `src/bvals/bvals_refine.cpp` の `ApplyNRFLDTwoPointGhost` がfine ghostを作り、`src/utils/nrfld_face_reconstruction.hpp` の `CoarseTangentialOffset` と `UseQuadraticNormalAtFace` が補正と面選択を担当する。`src/nr_multigrid/NRFLD.cpp` には物理残差用・線形作用用の界面momentを別々に組む箇所があり、ここまで同じstencil選択を渡す必要がある。前処理の作用素との整合は別途確認する。実験source commitと各環境変数は上記の技術報告に記録した。

## 6. データと再現場所

- 実験結果・解析：`tst/nrfld_validation/wor216_feng_20261211/REPORT_GUARD_HIGHORDER_20261214.md`、`analyze_guard_n128_20261214.py`、`results/guard_n128_vs_u256_20261214.csv`、`results/guard_n128_reference_20261214.pdf`。
- ガードの因果診断：`analyze_guard_mask_causal_20261214.py`、`analyze_skipany_resolution_20261214.py`、`analyze_skipany_224_20261214.py`、`results/guard_mask_causal_20261214.csv`、`results/guard_skipany_resolution_20261214.csv`、`results/guard_skipany_matched224_20261214.csv`、同フォルダのSlurm scripts。
- 先行の比較：`REPORT_CENTRAL_CUBE_20261213.md`、`REPORT_GUARD_GAUSSIAN_20261213.md`、`REPORT_LITTLEPI_SPEED_20261212.md`、`REPORT_DIRECT_FACE_20261212.md`、`REPORT.md`。
- 生データ：XD `/work/mizutaniks/wor216_guard_highorder_20261214`、WSL `/mnt/d/output/simulation/wor216_guard_highorder_20261214`。旧 `/home/kosuke/simulation/` pathは移動先へのsymlink。Job 364065（root128全方式）、364315（uniform256参照）。
- 比較に使ったbinary SHA-256：`4b967195cfcec4928011924862847ecb352e51e72def832e59089bc250028a83`。診断binary SHA-256：`3634dbdd9df5abfcca95dca6209ad0b37fd46f8061f9e05876cba98d90b8db62`。uniform256 input SHA-256：`f72648ab232a556f4978354518b615c7a16c3bc2581ea59b93e058b5973af29a`。各runのinput、hash、status、MPIログ、HDFは生データに保存。

**論文への採用可否：** 現在のpublication solverの説明・既存Verificationには変更なし。高次候補の数字は実験結果としてDiscussionや将来課題へ引用可能だが、採用済みFigureの差し替えやsolver統合には使わない。
