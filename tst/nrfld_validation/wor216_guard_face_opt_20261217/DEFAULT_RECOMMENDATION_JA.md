# WOR-216/232：試験問題とdefault設定の暫定判断（2026-12-17）

## 用語を分ける

- **現行AMR共通face方式**：粗細界面で保存的な共通fluxを使う。固定publicationコードでは多階層meshのdefault。
- **Tangential reconstruction**：coarse cellからfine subfaceへ接線方向の変化を再構成し、正値性用の共通縮小率を適用する。固定publicationコードでは多階層meshのdefault。`ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=0`で無効化すると、接線offsetは0になる。
- **Guarded normal quadratic**：正値条件が許すfaceで法線方向を二次化する追加opt-in。`ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1`で要求する。**guard offはtangential offではない。** guarded候補はtangentialが有効な時にのみ作用する。
- **post_schur_smooth**：FGMRES後の7点Jacobi。MG V-cycle内部の`npostsmooth`とは異なる。

## 何を試したか

| 試験 | 物理・格子 | 見たもの | 限界 |
|---|---|---|---|
| Smooth Fourier interface | 一定係数・放射拡散、固定SMR slab/cube、normal/tangential/斜め3D波 | BE cell-average参照との差、空間収束、方向対称性、保存 | 非線形coupled collapseではない。既存WOR-216系列の結果を再利用 |
| Variable-coefficient cube | 3D周期、中央SMR cube、密度contrast 10、可変flux limiter、Gaussian幅0.06、gas–radiation交換なし | guardの精度・正値性・保存、12-step回帰 | 局所的で滑らかな短時間試験 |
| Sharp Gaussian | 同系列の幅0.02および32配置の厳しい正値性試験 | 無条件二次補間の負ghost失敗とguard 32/32完走 | collapseの強非線形を代表しない |
| Coupled adaptive | gas/radiation双方変化、AMR regridとrestart、12 steps | 正値性・gas+Er保存、再起動、MPI/OpenMP | 一度のstagnation/accepted backward retryあり。MHD/table EOS長時間ではない |
| 5-node timing | root 128³、中央固定SMR cube、8³ MeshBlock、560 ranks、放射のみ、wide/sharp各60 steps×3 | guard有無のFLD時間、Newton/FGMRES、真の線形残差 | 性能目的。終端物理場の採用検証ではない。guard offも接線補間は有効 |
| Archived first-core checkpoint | WOR-124 cycle22553、material EoS/opacity、128 ranks、1 step | 元版とguard候補のrestart・短時間収束 | checkpoint作成sourceは別版。長時間軌道の正しさを立証しない |
| Recent magnetized collapse | WOR-231 c19885、回転・磁場・table EoS/opacity、動的AMR、320 ranks | full tangential失敗、two-point fallback、guard候補の線形/非線形収束 | **未解決のapplication gate**。WOR-216の合成問題とはsourceと物理が異なる |

WOR-231のc19885では、full tangentialのnative FGMRESは600反復後も相対残差約`0.0382032`で失敗し、tangential offのtwo-point方式は1 cycleで通過した。正値縮小率のJv微分を直すWOR-216試作でも同じ失敗が残った。guarded quadratic試作はFGMRESを12–14反復・`1e-6`以下まで収束させたが、Newtonが17反復後に停滞し、受理stepは0。従って「tangential自体の数学的バグ」「guardedがcollapseを修復」とは結論しない。別の旧小格子collapseではrestart長10→40でideal-gasのtangential-on失敗が解消した一方、table opacityの厳格残差問題が残り、均一格子でも失敗した。失敗要因は設定・係数・前処理・非線形条件によって異なる。

## defaultの暫定推奨

1. **保存的共通face fluxを維持する。** 既存の精度・保存性検証の基盤である。
2. **guarded normal quadraticはglobal defaultにしない。** 可変係数cubeでEr L1が35.7%減った一方、5ノードwideではFLD時間が2.345倍、sharpでは0.502倍と効果が逆転した。c19885のguarded試作もNewton段階で失敗した。opt-inで用途別に検証する。
3. **現行のtangential reconstructionを無検証で一律offにしない。** 斜め拡散で必要な接線方向の情報を失う。collapseの一例でoffが通ったことは、全問題でoffの精度がよい証拠ではない。ただし現在のfull-tangential設定が全applicationで頑健とも言えない。
4. **現時点では既存のtangential-on defaultを保留付きで維持し、collapseでは厳格なfull-solve fallbackを個別に使用・検証する。** fallbackはnative FGMRESの失敗を捕捉し、同じstepをtangential offの保存的two-point作用素でNewtonから解き直し、発動を記録し、再試行も不収束ならstepを受理しないものとする。WOR-231ではc19885から10 cycleの成功があるが長期・精度影響はまだ確定していない。これを全applicationのdefaultへ昇格する前に、真の残差、保存・正値性、固定SMRの斜め波、regrid/restart、長時間collapseを確認する。
5. **guardなしのpost_schur_smooth=16は維持する。** 32-rank 1-stepでは実際のSchur残差が`4.431e-12`から1回で`2.977e-14`、2回で`5.636e-16`へ減った。4回以降はこの問題では丸め床だが、5-node wideではpost値によってNewton回数が変わる。16を全問題の最速値とは呼ばず、勝手に縮めない。guarded opt-inでは7点postがguarded作用素と不整合なので未指定時0を維持する。

候補実装ではdriver構築時にguardの環境変数要求を読んでpost既定値を選ぶ。後からtangential fallbackでguardが無効になっても、そのprocessではpost=0が残る。この点は正しさより性能上の境界条件だが、全用途default化を検討するなら実際に選ばれた作用素とpost方式をログで確認し、fallbackの費用を測る必要がある。

結論として、**現在の候補を「全用途に正しい新default」として一本化する根拠は不足**。特にWOR-231 c19885は未解決の反例であり、長時間collapseとfallback後の精度を採用ゲートに含める。production solverやpublication branchの設定は本書では変更しない。

## 原資料

- `tst/nrfld_validation/wor216_jv_multinode_20261216/REPORT_JA.md`：5-node直接比較、post sweep、真の残差。
- `tst/nrfld_validation/wor216_guard_release_20261215/REPORT_JA.md`：guarded方式の一定/可変係数、coupled、restart、first-core 1-step。
- `tst/nrfld_validation/wor92_wor105_continuation_20261107.md`：旧小格子collapseでrestart・MG・opacityを分離。
- Linear WOR-231の2026-12-17コメント：c19885のfull tangential、Jv修正、guard候補、fallbackの直接比較。
