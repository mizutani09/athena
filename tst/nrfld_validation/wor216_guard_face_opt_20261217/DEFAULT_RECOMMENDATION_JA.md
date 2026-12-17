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

WOR-231のc19885では、full tangentialのnative FGMRESは600反復後も相対残差約`0.0382032`で失敗し、tangential offのtwo-point方式は1 cycleで通過した。正値縮小率のJv微分を直すWOR-216試作でも同じ失敗が残った。**旧guard候補`d8d3195f7`をWOR-231へ移植した別source**ではFGMRESを12–14反復・`1e-6`以下まで収束させたが、Newtonが17反復後に停滞し、受理stepは0。これは本branchのface最適化・guard時post既定0を含む**最新PR #21 binaryの直接試験ではない**。従って「tangential自体の数学的バグ」「guardedがcollapseを修復」「最新PR #21も必ず同じところで失敗」とは結論しない。別の旧小格子collapseではrestart長10→40でideal-gasのtangential-on失敗が解消した一方、table opacityの厳格残差問題が残り、均一格子でも失敗した。失敗要因は設定・係数・前処理・非線形条件によって異なる。

## 接線補間で解きにくくなる仕組みと二つの方式の差

fine側の界面セル値を`f0`、coarse側の対応値を`c`、二つの接線方向のfine sibling差から得るoffsetを`T_f`、4 subface共通の正値縮小率を`θ`とすると、現行のfine ghost値は `g_old=(f0+2(c+θT_f))/3`。接線補間を切る場合は`T_f=0`。接線補間ありでは`T_f`にfine sibling値が符号付きで入るため、各subfaceの法線fluxが接線隣接セルにも依存する。斜め勾配を表現できる反面、線形系の結合範囲が広がり、正値制限`θ`が切り替わると作用素が状態依存・区分的に滑らかとなる。線形solver/MG前処理にとって難しくなり得ることと、物理的に不適切な補間であることは同義ではない。

とくに3Dで接線のfine sibling値を`f_y,f_z`と置くと、コードのoffsetは`T_f=f0-(f_y+f_z)/2`。正値縮小が働かない`θ=1`の面では `g_old-f0=(2c-f_y-f_z)/3` となり、**この面の法線差分から`f0`の直接寄与が代数的に消える**。時間項や他の面まで消えるわけではないが、通常の二点差分より接線隣接セルへの結合が相対的に強い。これが対角優位性とMG近似を悪くする可能性がある。c19885で実際にこの機構が支配したかは、該当faceの`θ`、局所行、MG error modeを計測するまで未確定。

guard付き追加方式は、coarse側3×3近傍から接線offset`T_c`を作り、法線方向に隣接するfine値`f1`も使う。候補ghostは `g_quad=0.75 f0 + 0.5(c+T_c) - 0.25 f1`。`f0,c+T_c>0`かつ`g_quad≥0.1 min(f0,c+T_c)`等の局所条件を満たすfaceでだけ使い、危険なfaceでは元の`g_old`へ戻す。したがって滑らかな粗細境界では法線二次とcoarse側接線の高次候補、急峻・低背景では正値制限付き元方式になる。`-0.25 f1`の負weightを含むため、guardがghost正値性を守っても、行列の単調性やNewtonの全球収束を自動保証しない。

この高次faceの選択maskは一つの非線形solve内で保持される。最初の状態で安全だったfaceが全Newton試行状態でも安全という数学的保証にはならず、line search・positivity floor・retryを含むsolver全体で検証する必要がある。

実測の切り分け：c19885のfull tangentialでは600 FGMRES反復後の真の相対残差`0.03820323683`。正値縮小率の方向微分を修正した後でも`0.03820320694`で、既知のJv不整合だけでは説明できない。tangential offではFGMRES最大11反復で1 cycleを進めた。guard付き方式は線形solveを12–14反復で通したが、Newton 17反復後に規格化最大残差`5.2744e-4`で停滞し、total-energy成分が支配、受理step 0。最新の最大残差セル診断では粗細面隣接セルに集中したが、verbosity過多によるjob timeoutで全原因は未確定。元方式のFGMRES難化とguard方式のNewton停滞は**異なる失敗段階**である。局所作用素とMG前処理の不整合、opacity/EOS勾配、正値branch切替、total-energy線形化を仮説として扱い、現時点で一つを確定原因にしない。旧小格子でFGMRES restart長を10→40にするとideal tangential-onが通った事実も、接線補間自体の普遍的欠陥という説明に反する。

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
