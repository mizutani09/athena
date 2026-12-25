# WOR-236: SQUID FLD追加コストの要因分解

2026-12-25。対象は固定publication sourceの独立branch
`codex/wor236-squid-cost-20261225`。元ソース、default、論文原稿、採用図は変更していない。

## 条件と再現

SQUID CPU 1ノード、64 MPI ranks、1 thread/rank、各rank 64³セル×1 MeshBlock、
全体256³、周期領域[0,4]³。`nrfld_lis_performance_ideal`、VL2、HLLD、
固定dt=1e-4。FGMRES restart=20、MGは1 V-cycle、線形反復上限200。
本測定は1 warm-up + 90 timed steps。A/B/C/Gを3独立割当で各2回、
各割当の順序はA/B/C/G/G/C/B/A。全24件完走。表示はrank 0 complete-step
wallの中央値と四分位範囲（線形補間）、有効な遅い値も含める。

固定commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`、src tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`、元入力SHA-256
`36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`。
FLD binary SHA-256
`fc1a91daf9c51b7870030a79f62fd6e2dbf50a0cb5df558a654aa7a404bd7121`。
PBS、module、pinningとrun別のSHAは`results/raw_logs.tar.gz`と
`results/run_summary.csv`に記録する。

`python3 tst/wor236_squid/prepare_inputs.py`で入力を再生成し、
`python3 tst/wor236_squid/initial_diffusion.py --output tst/wor236_squid/initial_diffusion.csv`
で初期場係数を再計算できる。PBS scriptsはこのディレクトリ。
生ログからの再集計は
`python3 aggregate.py REMOTE_ROOT --output run_summary.csv --jobs-output jobs.csv`、
`python3 summarize_results.py run_summary.csv summary`、
`python3 plot_results.py run_summary.csv wor236`。

[SQUIDの公式構成](https://www.hpc.cmc.osaka-u.ac.jp/squid/)はCPUノードを
Xeon Platinum 8368×2（76物理core）、256 GiBと記載。
[ジョブクラス表](https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/jobclass/)
の通常SQUID queueを使用した。各ジョブのmoduleは
`BaseCPU/2025 hdf5/1.12.3.mpi`、`OMP_NUM_THREADS=1`、
`I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core`、`mpirun -ppn 64`。
`paired_rss`の記録ではicpx 2023.2.4、Intel MPI 2021.11。
12件の1ノードjobは合計2.0903 elapsed node-hoursを使用した
（`jobs.csv`、計算中の割当時間、課金pointとは別）。

## 固定dt=1e-4の結果

| Case | 条件 | n | 全step中央値 [Q1,Q3] s | FLD solve中央値 s | 陽的更新中央値 s | 線形反復/solve |
|---|---|---:|---:|---:|---:|---:|
| A | FGMRES+MG、tol 1e-8、force ON | 6 | 1.66588 [1.66088,1.66963] | 1.01590 | 0.56277 | 6.011 |
| B | FGMRES+MG、tol 1e-6、force ON | 6 | 1.45735 [1.45268,1.45909] | 0.81285 | 0.56088 | 4.289 |
| C | FGMRES+MG、tol 1e-4、force ON | 6 | 1.42675 [1.42439,1.43270] | 0.77602 | 0.56146 | 3.978 |
| G | FGMRES+MG、tol 1e-8、force OFF | 6 | 1.53118 [1.52238,1.53324] | 1.00099 | 0.49452 | 6.011 |

同じ割当内で対応させたA/B、A/C、A/Gの速度比中央値はそれぞれ
1.144、1.164、1.086（各6対）。AからCへの完全step短縮は約14%。
陽的更新はA/B/Cでほぼ同じため、主な短縮は陰的FLD solveにある。
輻射力OFFのGは異なる物理条件であり、A/Gは数値精度の比較ではない。

基準MHD-onlyのWOR-229 1ノード20試行中央値は0.292479 s/step、
従来Aは1.614422 s/step。今回の同日MHD再測定は約0.292 s/step。
同日Aの中央値は1.666 s/stepで、旧系列より約3%遅い。
コード差の影響としては解釈しない。MHDとの同一割当内比は
`paired_rss.pbs`の前後対で5.675（1割当、2対）。この割当の
MHD中央値は0.291914、Aは1.656510 s/step。A−MHDの追加
1.364596 s/stepのうち、FLD solve 1.021191 s（約74.8%）、
陽的更新の増分0.280107 s（約20.5%）、残り準備・同期・後処理等が
約4.7%。これは同じ割当の内訳であり、MHD+FLD−MHDを丸ごと
陰的時間とみなした値ではない。

同一割当で`/usr/bin/time`を各rankに付け、64/64 rankのRSSを収集。
全rank最大peak RSSはMHD 469836 KB、A 1015104 KB、
B 1019172 KB、C 1011168 KB、G 1020092 KB。
これはHDF5最終出力を無効にした計時条件での値で、
rank 0だけからの推定ではない。

AではFLD solveが全stepの約61%、陽的更新が約34%。MHD-onlyの
陽的更新より、FLD有効時の陽的更新も長い。force OFFでもGの陽的
更新は0.495 s/stepであり、FLD有効バイナリ内の追加処理が残る。
`fld_solve`と`explicit_integrator`はsource `src/main.cpp`で分離して
計時され、`fld_solve`はNewton/Schur線形解法とその通信を含む。
`src/utils/performance_timer.hpp`の開始barrierは計時窓の外。
各runの全64rank timerを照合し、全rank最大wallはrank 0と一致した。

### 12/25追加：`fld_solve`内部の計測専用プロファイル

固定publication sourceのバイナリと、タイマーだけを追加した独立branch
`codex/wor236-squid-profile-20261225`（commit `e0583e185`）を
SQUIDの同一1-node allocationで交互に実行した。build job `1958186.sqd`、
measurement job `1958234.sqd`。64 MPI ranks、64³ cells/rank、1 warm-up後に
30 timed steps、順序は元版/計測版/計測版/元版。先行する4 timed stepsの
短時間試験も同順で全件成功した。8試行すべて完走した。
元版と計測版の全31線形solveについて反復数と真残差の列が完全一致し、
各stepのNewton反復数・残差も一致した。全64rankのcomplete step時間の
最大はrank 0と約0.00001秒/step以内で一致した。

| `fld_solve`内の非重複区間（rank 0） | 秒/step | `fld_solve`比 |
|---|---:|---:|
| Newton内、線形driver外 | 0.21160 | 20.7% |
| 線形driver内、FGMRES外 | 0.06501 | 6.4% |
| FGMRESからのMG前処理 | 0.53195 | 52.1% |
| FGMRESからのSchur作用素適用 | 0.08080 | 7.9% |
| FGMRESの明示的なMPI_Allreduce | 0.06225 | 6.1% |
| FGMRES残部 | 0.06943 | 6.8% |
| **合計 `fld_solve`** | **1.02104** | **100%** |

計測版2回の中央値。各runの区間は厳密に足し合わせて`fld_solve`に閉じる。
FGMRES全体は約0.74443秒/step（約72.9%）、MG前処理は1 stepあたり
約6.03回呼ばれ、その中に通信と待機も含む。作用素適用は約7.03回、
明示的な全体reductionは約21.1回/step。全64rank×2 runでもMG前処理
は0.53006–0.53625秒/stepと比較的安定した。一方、全体reductionは
rank 0で0.06225秒/stepだが、全rank中央値は0.00484、範囲は
0.00166–0.06480秒/step。rank 0のreduction時間には待機が含まれる。
MGや作用素内部の通信はその区間に含まれるため、MPI総時間を
0.06225秒とは解釈しない。

30-stepのcomplete stepは元版1.65209/1.65870、計測版
1.65895/1.64785秒/step。中央値は元版1.65539、計測版1.65340で、
この1割当では計測負荷を時間変動から分離して検出できなかった。
buildと測定の実働時間に相当する資源消費はそれぞれ0.03132、
0.08399 node-hour、合計約0.11532 node-hour。計測版binary SHA-256は
`b52f3371c4488c609b5ebb50c817657cc75439ceef5959a46620dd6b1745875e`。
生ログarchive `results/profile_archive.tar.gz` SHA-256は
`c3e70a05f9fc2c519887c1794ab17d34ff1ef45e9d53139f25aae863bdf34b94`。
`summarize_profile.py`から`profile_ab.csv`、`profile_runs.csv`、
`profile_summary.csv`、`profile_rank_spread.csv`を再生成できる。
この内部計測はSQUID 1-node・この連成問題に対する診断で、他のdtや
大規模ノード数で同じ割合を保証するものではない。

線形真相対残差の最大はAで9.9184e-9、Bで9.9372e-7、Cで
9.9235e-5。全runの非線形残差は閾値1e-8を満たし、
保存されたNewton L2の最大はA 2.405e-11、B 2.872e-10、
C 2.932e-11。Cでは6 run中、合計6回の追加Newton求解が生じた
（540 timed stepsに546線形solve）。A/B/Gは各540 solve。

D（FGMRES+Jacobi）、E（BiCGSTAB+Jacobi）、F（Eでforce OFF）は
64rankの短い試行で200反復上限に達した。失敗したsolveの真相対
残差はD 1.701e-2、E 7.788、F 5.722（目標1e-4）。
これらは速度測定ではなく未収束結果として保存し、完走系列に
混ぜない。1rankのEは完走したため、この失敗は固定した64rankの
全体問題に対する結果であり、BiCGSTABそのものの一般的な失敗ではない。

## 数値健全性

同一物理条件・時刻0.0091の最終場をHDF5で直接照合。
A→Cの相対L2差はrho 2.04e-13、press 2.57e-11、Er 4.03e-12。
最大絶対差は順に1.60e-9、8.09e-8、2.66e-12。
A/Cのrho、press、Er最小値はすべて正（`field_A_C.json`）。
90stepの履歴で質量相対変化最大はA/B/Cとも5e-14未満、
ガス+輻射全エネルギー相対変化最大はA 1.7e-14、B 3.6e-14、
C 1.1e-12未満。これはこの滑らかな固定問題に対する精度評価で、
AMR・shock・table EOS等へ自動的に外挿しない。

Newtonを文字通り`nr_niteration=1`にすると、固定版のゼロdt初期化が
ゼロ欠損に補正を試みbacktrackingで停止した。別診断で通常閾値を
残し最大1補正にしたところ、次のゼロdtの初期平衡化で1補正が受理
された後の非線形L2はC 1.52e-5、E 6.22e-5、F 3.99e-5で、
目標1e-8から離れたため計算は停止した。物理step到達前の診断であり、
これらを高速な完走計算とは扱わない。
通常A/B/Gの計時窓ではすでにNewtonは1回/stepであり、
Newton回数削減だけではAの費用を説明できない。

## 拡散数とMGの適用範囲

初期PGen場と固定版の面勾配・面opacity・flux limiter式を再構成した。
dt=1e-8の初期面D_f dt/dx²のmin/median/maxは
50.47/80.27/863.24。dt=1e-4では各1e4倍。
実際の初回陰的求解前には陽的更新が入るため、これは初期場の
再構成値であり、求解直前に保存した係数ではない。

指定されたdt=1e-8,1e-7,1e-6,1e-5,1e-4の短時間screenでは、
FGMRES+MG/tol1e-4が5/5完走、BiCGSTAB+Jacobiは
tol1e-4・1e-8のどちらも0/5完走。1e-8のMGは4/5完走し、
dt=1e-4の1回だけ200反復・真残差2.414e-8で停止した。
同条件Aの90step×6は完走したので、単発の失敗を除外せず記録する。

追加の低dt系列では、dt=1e-11、1e-10、1e-9でMG/Jacobiとも
tol1e-4に収束した。初期面拡散数中央値は順に0.0803、0.803、8.03。
30 timed step×3独立割当・各条件2反復の結果は次の通り。

| dt | MG中央値 [Q1,Q3] s | BiCGSTAB+Jacobi中央値 [Q1,Q3] s | 同一割当内MG/BJ比中央値 |
|---:|---:|---:|---:|
| 1e-11 | 1.19769 [1.19202,1.23543] | 1.16580 [1.15878,1.19715] | 1.032 |
| 1e-10 | 1.34917 [1.34009,1.38137] | 1.99424 [1.98917,2.03773] | 0.677 |
| 1e-9 | 1.05283 [1.04476,1.08794] | 1.91176 [1.90599,1.93924] | 0.554 |

dt=1e-11ではJacobiが約3%速く、1e-10ではMGが約1.48倍、
1e-9では約1.81倍速い。dt=1e-9では30 timed steps中の線形solveが
中央値13回のみで、後半は初期欠損が停止閾値を満たすstepがある。
他の2 dtは30回。従ってdt間の全step時間を単純な行列条件数の
系列とは解釈しない。同じdtでの両解法の比較は同一物理条件と
同じstep窓に基づく。

単発pilotのFGMRES+Jacobiでも全3 dtで収束したが、dt=1e-9では
82.75反復/solve、BiCGSTAB+Jacobiは47.67反復/solve、FGMRES+MGは
4反復/solveだった。Jacobiを使う低dtでのKrylov法の差は
確認できるが、このpilotは3 timed stepsだけなので本文の主速度比には
採用しない。
同一dt・4 stepのMG/BJ最終場差は、Erの相対L2で順に
1.58e-8（1e-11）、2.11e-7（1e-10）、7.26e-7（1e-9）。
rho/pressの差はより小さく、すべて正値。30-step反復系列のNewton
L2最大は全条件で1.56e-9未満、真線形残差は1e-4未満。
質量相対変化は全条件6e-15未満、ガス+輻射エネルギー相対変化は
MGで1e-11未満、BiCGSTAB+Jacobiで7.4e-10未満。
異なるdtの固定step計時は同じ物理時刻までの計算コストではない。

## Flock et al. (2013)との関係と論文向け結論

[Flock et al., A&A 560 A43 (2013)](https://files01.core.ac.uk/download/pdf/52677532.pdf)
の円盤計算における輻射module 22.5%、MHD 76.3%は同一アプリ内の
時間割合。30反復固定は別のweak scaling試験。彼らはJacobi前処理の
BiCGSTAB・相対L2閾値1e-4を用い、円盤計算では輻射力を無視し、
T⁴の一次線形化を使う。今回のFはその厳密再現ではない。
問題、光学的条件、物理項、Riemann処理、出力と計時範囲が異なるため、
22.5%からAthena++の速度順位を推測しない。

この固定3D問題で高い倍率を生む主因は、強い拡散に対する陰的FLD
solve（Aの全stepの約61%）と、FLD有効時に増える陽的更新の両方。
線形許容値を1e-8から1e-4に緩めたCは今回の場・保存性を保ちながら
全stepを約14%短縮したが、Jacobi+BiCGSTABを同じ問題に適用すると
未収束。低拡散数ではJacobiが安く、拡散数が増えるとMGの反復削減が
コストを上回る。従って1e-8がこの滑らかな試験に必要とは言えないが、
production default変更を支持する一般的証拠ではない。

論文Performance節には、A/B/C/Gの内訳・許容値依存、
Jacobi系の未収束と拡散数、Flockとの非同条件性を短く載せる価値がある。
低dtの逆転点とNewton1初期化の挙動は補助的な検証として扱う。

## 未確認点とデータの範囲

- D/E/Fの本測定は未収束のため存在しない。失敗時間をゼロまたは
  有効な高速値としては集計していない。
- MG tol1e-8、dt=1e-4の単発短時間試験で1件の線形上限到達があった。
  Aの90-step×6とは数値設定が同じ（dt表記だけ異なる）だが、
  原因は特定できていない。有効な遅い値や失敗を除外していない。
- RSSの全rank最大は1割当で計測した。MPI通信は`fld_solve`等の
  壁時計時に含まれるが、MG内部とMPI通信それぞれの独立した秒数は
  この固定版のtimerでは出力されない。
- 面係数は初期PGen状態の再構成で、陽的更新直後の全rank係数dump
  ではない。低dt 30-step系列では1e-9で後半のsolveが省略されるため、
  同じ初回線形系だけのコスト曲線ではない。
- GitHubには全rankのtext logs/timers/RSSを圧縮保存した。
  大容量HDF5はSQUID作業領域に保管し、同時刻のfield差・正値性を
  `results/field_*.json`へ記録した。
