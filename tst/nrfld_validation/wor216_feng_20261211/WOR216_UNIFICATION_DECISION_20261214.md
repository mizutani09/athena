# WOR-216: 統合版に入れる粗細界面手法の判断メモ

2026-12-14。**実装作業の引き渡し文書**。ここではsolver、既定値、論文TeX、採用済みFigureを変更しない。
実験結果の主な出典は本ディレクトリの `REPORT.md`、`REPORT_FOLLOWUP_20261212.md`、
`REPORT_LITTLEPI_SPEED_20261212.md`、`REPORT_DIRECT_FACE_20261212.md`、
`REPORT_ERROR_FOCUS_20261212.md`、`REPORT_CENTRAL_CUBE_20261213.md`、
`REPORT_GUARD_GAUSSIAN_20261213.md`、`GUARD_SPEED_AND_INTEGRATION_20261213.md`。
固定publication solverは commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`、
`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`。

## 結論と導入順

1. **統合版の既定方式は固定publication solverの保存的な共通fine-face fluxと既存の補間を維持する。**
   2Dで平坦な界面・一定係数・正値scaleが非作動ならFeng et al. のLIF Δ型に代数的に近い。
   FengのFAS force/mass correctionを追加適用しない。既存の共通fluxと二重補正になる。
2. **第一の高次候補は、cell-average整合の法線二次式と粗側の接線再構成を、面ごとの正値ガードで選ぶ方式。**
   `G_H=0.75 F0+0.5 C_t−0.25 F1`。これは論文のpoint-value QIF Πの式をそのまま使ったものではない。
   実験原型は `codex/wor216-gaussian-guard-20261213`、commit `cbe2bb3bd`、
   `src` tree `2cff2328b59e404ff05cef3a5ff4de0ab3f9cffc`。
   **統合時点では既定値offのopt-in**にする。原型を丸ごとmergeせず、必要な物理face演算、
   境界fill、Jacobian作用、共通fluxと試験だけを固定版に移す。
   現在の原型はそのままproduction有効化する品質には達していない。
3. 高次候補を将来既定化する判断は、下記の安全・精度・速度ゲートを通った後に行う。
   現行の論文採用値は、その判断のために変更しない。

### 手法別の判断

| 手法 | 今回の位置づけ | 根拠・制約 |
|---|---|---|
| 現行の保存的共通face flux＋正値保護された補間 | **既定として維持** | 既存の検証とアプリケーションで使用。界面の法線勾配誤差は残る。 |
| 粗側接線のcentered little-Π型のみ | 比較用opt-inに限る | 10倍opacityのroot64外側SMRでL1 `4.02976e-6→3.99248e-6`（0.93%）。3回のloop時間中央値は`1.578→1.626 s/step`。係数に負値を含み、正値は保証しない。 |
| 無条件のcell-average法線二次＋粗側接線 | **既定採用不可** | 滑らかな問題では有効だが、正のGaussian32条件のうち31条件で負のEr ghostにより失敗。 |
| **ガード付き法線二次＋粗側接線** | **次の統合候補、既定off** | Gaussian32/32完走、無条件高次1/32。幅0.04のguard/current L1比中央値0.665。中央Gaussianのroot64 SMRではuniform128数値参照へのL1が`1.77578e-9`、uniform64の`3.14952e-7`より小さい。ガードは完全な正値性証明ではなく、現行静的mapの寿命管理も未完成。 |
| 正係数だけの片側coarse補間 | 見送り | 同じroot64外側SMRでL1 `6.16947e-6`、little-Πの`3.99248e-6`より悪い。Newton/FGMRES `24/108` 対 `12/60`、2回の時間中央値で57%遅い。正係数だけでは完全なFLD stepの正値性を証明できない。 |
| Fengの文字どおりのpoint-value QIF Π・Λ | 見送り | NR-FLDの主変数はcell average。point-value式の直用は整合しない。Λの一般的edge/corner通信も未確認。 |
| 法線三次ghost、直接fine-face三次導関数 | 研究用に保持 | 一定opacityの滑らかな問題では二次よりわずかに低L1。10倍変動opacityでは二次の方が低L1。広いstencil、負値と反復増を伴い、直接face法に明確な大域精度・速度優位はなかった。 |
| guard cache、MG係数階層cache、MG 1/1 | **solver既定値には入れない** | guard cacheは3/3の同一binary比較で遅い。係数cacheは5組で速遅が混在。MG 1/1は局在Gaussianで5/5速く時間比中央値0.913、滑らかな問題では中央値1.014で遅くFGMRES 67→84。 |

ここでのL1は保存した有限解像度のuniform数値解との差であり、連続問題の厳密誤差ではない。
上記の問題間で物理状態・格子・計測ノードが異なる値を、同一条件の横比較として扱わない。

## 統合実装に先立って必要な修正

**パッチの切り出し。** `cbe2bb3bd` はそれ以前の多数の実験flagsとpgenに依存する。
実験branch全体を統合版へmergeしない。固定publication commitから専用branchを作り、
ガード付きcell-average二次方式に必要な最小差分のみ移す。Feng LIF Δ相当の既存経路を
確実に残し、実験用のcubic/direct-face/literal QIF/convex/高速化flagsは移植しない。
モード名とinput設定を明示し、同時指定できない組合せは開始時に拒否する。

**面選択と正値性。** 原型は `std::map<(MeshBlock*,face,k,j,i),bool>` を静的に保持し、
`ncycle` 変化時に全消去する。これはthread safety、MeshBlock移動・再格子化、restart、
step retryの寿命を明示していない。MeshBlockが所有するface maskを確定した時点で凍結し、
全Newton・FGMRES評価で同じ選択を使う。retryとregridで明示的に失効させる。
現行の `G_H≥0.1 min(F0,C_t)` は初期状態での経験的判定であり、Newton途中と更新後の
active Erの正値を保証しない。fallbackのghost、gas内部エネルギー、face coefficient、
非線形step受理まで確認する。ガードが働いたface数と分布を出力する。

**離散作用素の一致。** Fineの物理残差、coarseの面積積分共通flux、Schur/Jacobian作用、
MG前処理に使うface値の関係を一つの仕様として定義する。凍結係数のassembled stencilと
matrix-free Jvを比較し、face別・全体の一致を調べる。既存・guard両方のglobal Jv監査で
粗細L2相対差が約`5.339e-7`残った。guard固有の悪化はなかったが、未解決のまま
production既定化しない。保存性はsigned global driftだけでなくsubface積分fluxの相殺を検証する。

**post-Schur smoothing。** 多段格子の既定 `post_schur_smooth=16` は、実験高次face作用素と
異なる7点作用素でFGMRESの補正を後処理し、追加Newton solveを生んだ。
`post_schur_smooth=0` の同一binary試験ではcell-average二次の一定opacity
`36 Newton/173 FGMRES→12/53`、10倍opacity `24/72→12/36`、最終Er差は約`10^-12`。
これは高次モードで後平滑化を省く合理的な試験根拠だが、全物理・AMRでの既定値変更の
根拠ではない。統合時は高次opt-inに対し、(a)整合するpost smootherを実装・検証するか、
(b)inputで明示的に`post_schur_smooth=0`を指定し、実験条件として記録する。
暗黙のsolver設定変更を避ける。

## 高次精度化の次の研究順

**1. ガードの連続blendを単体試験する。** 現行は高次を使うか低次へ戻るかの二択。
同じ共通fluxのもとで `G=G_L+θ(G_H−G_L)`, `0≤θ≤1` とし、ghostの下限を満たす最大θを
選ぶ案は、滑らかな領域で高次を保ちながら急峻な領域で徐々に抑える可能性がある。
θの固定方法をNewton/Jvと整合させる。ghostの下限と全更新の正値性は別なので、
sharp Gaussian、opacity jump、matter coupling、regridで独立に検証する。
[Overton-Katz et al. (2023)](https://doi.org/10.1002/fld.5165)は保存性と有界性を両立する
高次AMR補間の参考だが、その方式をNR-FLDへそのまま適用できると仮定しない。

**2. 法線gradientだけでなく、実際のlagged係数との積 `D_face ∇_n E` の誤差を分離する。**
一定係数の局所oracleでは三次・直接faceが二次より良くても、10倍変動opacityの時間発展では
二次の方が低L1だった。実行時のface coefficientとface-normal gradientを保存し、
manufactured variable-coefficient問題でflux、divergence、全体L1を分けて評価する。
係数を考慮した保守的なsubface transmissibilityが有効なら、ghost補間の小改変ではなく
新しい作用素として残差/Jv/MGを同時に導出する。

**3. 格子配置を同じ重要度で扱う。** 10倍opacityのroot32固定SMRでは同じセル数のまま
中央から外側へ細分化を移すと、cell-average二次のL1が`3.6824e-5→1.2866e-5`
（65.1%低下）。法線stencilだけの13.1%改善より大きい。root64でも外側配置が最良。
ただしこれは保存済み誤差を見て選んだ固定配置であり、汎用AMR indicatorではない。
独立した別問題・別時刻で、Erと係数場の指標が同じ配置を選べるか調べる。

**4. 方式ごとの「目標精度に達する総計算時間」を測る。** 1 step時間だけではSMRの利点を
判断できない。Gaussianのguard SMRはuniform128の23.4%のactive cellsだが時間は66.8%。
局在問題ではuniform64より177倍小さい*uniform128との差*を得て、uniform128より33.2%速い。
滑らかな全域問題では粗い領域の誤差が支配し、SMRのL1改善はなかった。
必要な解像度、収束反復、memory、MPI規模まで含めて比較する。

### 高次候補の採否ゲート

- 固定periodic slabと中央cube、box、edge/corner、x/y/z回転・反射、複数解像度で
  exact cell-average基準の空間収束、局所face-flux誤差、保存性、Er正値を確認する。
- 10倍/100倍の滑らかな係数、鋭い係数界面、可変flux limiter、matter-radiation coupling、
  thermal wave、動的regrid/restart、保存済みcollapse checkpointの短時間試験を分けて行う。
- 各stepのNewton/FGMRES/MG、真の線形・非線形残差、retry/fallback面数、peak memory、
  同精度までのwall timeを記録し、許容誤差を緩めない。
- OpenMP/MPI MeshBlock境界でも同じface選択、共通flux、Jacobian作用が得られることを確認する。
- 精度・安定性・速度のどれかが悪化した問題を隠さず、対象範囲を明示する。

## 別チャットの統合担当への最短指示

> 固定publication commit `54494e9e`/src tree `62db17d4` から専用branchを作る。
> 現行の保存的共通face flux/既定値を維持。`cbe2bb3bd` のガード付きcell-average法線二次
> ＋粗側接線補間を最小差分としてopt-in移植する。実験branchを丸ごとmergeしない。
> 静的face mapの寿命・thread safety、retry/regrid/restart、fallback時の残差/Jv/共通flux、
> 既存global Jv差、post-Schur smoothingを先に解決する。上記ゲートを満たすまでdefault off。
> cubic/direct-face/literal Feng QIF/convex/guard cache/MG設定変更は統合しない。

## 参照

- [Feng et al. (2018), conservative adaptive FAS multigrid](https://www.sciencedirect.com/science/article/abs/pii/S0021999117307404)。
  原論文のLIF/QIF・zombie/FAS操作と、NR-FLDの物理face fluxを区別する。
- [Overton-Katz et al. (2023), bounded conservative high-order AMR interpolation](https://doi.org/10.1002/fld.5165)。
  有界blendの研究上の参考であり、本実装での性能・収束性の根拠ではない。
