# WOR-227: 12/10 CPU大規模候補と再現性

## 結論

内側FGMRES許容値 `1e-8 → 1e-6` は**数値計算を変更する実行設定**であり、
Schur行列作用やMGの数学的に同じ計算を高速化したコード変更ではない。
固定ソースの滑らかな周期3D coupled HD+FLD（256³セル、32³ブロック、
2ノード128 ranks、4ブロック/rank）では、2つの独立Slurm allocationで
A/B/B/Aを実行し、FLD solveはそれぞれ25.3%、24.8%短縮、計測区間の
全wallは17.8%、18.9%短縮した。収束回数・真残差・保存量は下記を参照。
ただしこれを論文の物理applicationやproduction defaultへ転用しない。

既存weak-scaling条件の64³ cells/rank、1ブロック/rank、112 active ranksでは
同じ設定の全wall比は allocation `361418` で0.960、`361419` で1.020。
後者の有効な遅いB1を除外しない。短い20-cycle測定での全体改善は
再現していない。採用済み1–20 node性能図とWOR-223の50/104-node jobは
更新・再実行していない。

## 固定条件と測定の位置付け

- 論文実行ソース `54494e9ee31c8abf87e2a7b9429748516383dd5d`、
  `src/` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`。論文用
  source、restart、solver defaultに変更なし。
- **Cubic/multi-block**: 256³セル、32³ cells/block×8³ blocks、2ノード、
  128 MPI ranks、64 ranks/node、4 blocks/rank、`dt=1e-5`、20 cycles
  （warmup 1＋計測19）、FGMRES restart 10/max 300、厳格Newton
  `nr_threshold=1e-8`。Intel 2024.0 / Intel MPI 2021.13 / parallel HDF5
  1.14.5、`-O3`、1 thread/rank。fixed binary SHA-256
  `0145c278b803bc3366f1358b1adfdf229c1151b07f653bcfb1ce48233a14b134`、
  実効input SHA-256
  `0466a2b32c2ba12a5947f0a3e6a6155dedcf7bc5f2bd05962553ff7e74d2b697`。
  2 allocationとも `cna192,cna193`、M-test-a、node exclusive、
  `srun --cpu-bind=cores`、共存snapshotは自jobのみ。
- **64³ cells/rank weak condition**: 448×256×256セル、64³
  cells/block、112 ranksを1 active nodeに配置。M-test-aの割当は
  2ノードだが `srun -N1 -n112 -w cna192` で1ノードだけ使用。
  `dt=1e-4`、20 cycles、同じwarmup、coupled MHD+FLDの既存weak入力。
  Intel oneAPI `PrgEnv-oneapi/2025.1`、binary SHA-256
  `f04f935016d68b3f579819dbb0da4b51caffb3600a39f37d4f9db95eb8e2b820`、
  input SHA-256
  `36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`。
  `361418`/`361419`は同じ履歴出力設定。`361420`は保存量確認用に
  `output1/dcycle=1`にした別protocolで、速度値は前2件とpoolしない。
  3 allocationともactive node `cna192`、共存snapshotは自jobのみ。
- どちらの問題も周期的で滑らかな性能proxy。深いAMR、collapse、
  shockの物理applicationの採否ゲートとは区別する。WOR-227既存の
  128³/8-rank field-output確認では、tol変更後のfloat32 `rho`, `press`,
  `Er`は要素ごとに一致し、速度差は最大1 float32 stepだった。

## 実行結果

表のA/Bは各allocation内の2腕の中央値。wallとFLDは各腕の
**全rank中最大の19計測cycle合計秒**で、初期化やwarmupは含まない。
4腕すべてを保持したJSONは `wor227_results_20261210/`。

| Job / 配置 | A wall | B wall | B/A wall | A FLD | B FLD | B/A FLD | FGMRES A→B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 361416 / cubic 2-node | 8.434 | 6.937 | 0.8225 | 6.003 | 4.484 | 0.7470 | 155→112 |
| 361417 / cubic 2-node | 8.497 | 6.888 | 0.8107 | 5.944 | 4.470 | 0.7520 | 155→112 |
| 361418 / weak 1 active node | 22.438 | 21.538 | 0.9599 | 13.122 | 12.318 | 0.9387 | 219→195 |
| 361419 / weak 1 active node | 22.475 | 22.914 | 1.0196 | 13.195 | 12.879 | 0.9760 | 219→195 |
| 361420 / weak保存量確認 | 22.823 | 21.804 | 0.9553 | 13.400 | 12.317 | 0.9192 | 219→195 |

`361419`のB1はwall 23.581 s、FLD 13.571 s、explicit component max
9.116 sで、B2は22.247/12.186/8.464 s。Newton/FGMRESの反復列は
B1/B2で一致し、node snapshotも自jobのみ。遅い測定は有効として残す。
同一allocationのB腕のwall幅は `361418` 0.136 s、`361419` 1.334 s。
allocation間のB中央値も21.538→22.914 sと変動した一方、A中央値は
22.438→22.475 s。原因は未分離で、同一日・同一物理ノードでの
allocation差と腕内変動だけを評価した。異なる日/異なるノードの反復は未実施。

すべて20サイクル完走・厳格Newton収束。cubicではFGMRES call数が
20→21（初期化時の追加callを含む）、総反復は155→112、
reduction callsが543→399、最大真線形相対残差が
`9.671e-9→2.718e-7`、最大Newton残差が
`2.749e-11→2.614e-10`。weakではreduction callsが720→648、
最大真線形相対残差が`9.714e-9→4.683e-7`、最大Newton残差が
`1.172e-10→5.831e-10`。いずれも各自のFGMRES目標と共通の
Newton `1e-8`目標を満たした。cubicの履歴は各A腕同士・各B腕同士で
byte一致、A/B間では全エネルギー最大差`8.87e-12`、放射エネルギー
`1.33e-11`、質量`1.14e-13`。weakの履歴出力付き`361420`では
質量履歴は一致、全エネルギー最大差`2.62e-8`（値のスケール約`1.01e5`）、
放射エネルギー`1.02e-8`（スケール約74）。大規模のcell-wise最終場は
保存していないため、この履歴比較を全場一致とは呼ばない。

Slurm `sacct`の最大task RSSはcubicの8腕で453,460–456,144 KiB。
weakの各腕の`/usr/bin/time`最大rank RSSは989,344–997,264 KiB
（保存量確認jobでは991,504–995,740 KiB）。tol変更で大きな
memory低減は見られない。両機で計測方法が異なるためRSS絶対値を
配置間比較しない。

## MGと通信の計装内訳

既存の独立診断source `41f2876a872bdc729d2e3ce79a73b4e32b9eef1a`
（`src/` tree `973ea5d83035da38bcbe24e717d88b3db0ae30a2`、
binary SHA-256
`497ef468d8e79cf9e6a694c825b9d9ea94253ae5eebd0f7eb93289408521cabb`）
でcubicと同じA/B/B/Aをjob `361427`にて実行した。
全腕のHSTは対応するfixed source `361416`のHSTと**byte一致**。
計時器にはoverheadがあるので、こちらのwall比0.8381を固定版の
速度比として採用しない。

| 128 ranksの各rank中央値、20 cycles | A中央値 | B中央値 | B/A |
| --- | ---: | ---: | ---: |
| MG境界送信通数 | 720,360 | 522,560 | 0.7254 |
| MG境界送信bytes | 321,857,920 | 236,848,640 | 0.7359 |
| MG受信ルーチン内の計時秒 | 1.1673 | 0.8527 | 0.7305 |
| `MPI_Iprobe`内の計時秒 | 0.5941 | 0.4331 | 0.7290 |
| `MPI_Test`内の計時秒 | 0.3203 | 0.2349 | 0.7335 |

この減少はFGMRES反復が155→112回になり、MG前処理の呼出しが減る
ことに伴う。MPIの待ち時間だけを分離した値ではなく、rank集約や
通信実装改善の効果でもない。MGの最速1 block/rank配置では既存の
peer当たり複数境界がなく、H16/H73型rank集約は依然未実装・保留。
smoother展開、現行centered-face fast path、`MPI_Iprobe`削除は
既存試験で改善せず、今回再試験しなかった。

## SQUIDと引き渡し

2026-12-10の非対話SSHは`Permission denied (keyboard-interactive)`。
ユーザー指示によりSQUID実行は今回保留。公式仕様と1-node用
固定sourceビルド/64-rank A/B/B/Aテンプレートは
`tst/wor227_cpu_mg/SQUID_README_20261210.md`以下に保存した。
SQUIDのcompiler/MPI実module、rank配置、実行可能problem size、
SQUID内B/A比は実測しておらず、XDとの絶対wall比較を作らない。

論文には既存の固定source・採用済み性能図を維持する。今回の
FGMRES設定は滑らかなproxyでの将来の性能改善研究とし、collapse等の
application別に真残差・Newton収束・保存量・全場を確認してから採否を
判断する。異日/異ノードの反復も後続研究の課題。

Raw receipts: XD `/work/mizutaniks/wor227/{tol_abba_multiblock_20261210,weak64_tol_abba_20261210,tol_abba_diag_multiblock_20261210}`。
ローカルmirror: `/home/kosuke/simulation/wor227_raw_20261210/wor227_abba_raw_20261210.tar.gz`、
SHA-256 `c848f34287289d5c27b9984225fd357ca2b599f63e5a1a4d5fae5a6dd2cababd`。
4,571 archive entries、各jobのinput/binary/runner hash、module、node、
時刻、共存snapshot、全rank timing、stdout/stderr、履歴を含む。
