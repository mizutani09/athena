# WOR-216 guarded interface: 統合候補とXD回帰検証（2026-12-15）

## 結論と適用範囲

固定publication commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`、`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf` から独立branchを作り、coarse-side tangential reconstruction と guarded normal quadratic だけを切り出した。Feng比較用のほかの補間方式は含めない。切替は `ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1` で、既定では無効。既存のshared-face coefficientとtangential reconstructionが有効な場合だけ作用し、full-solve retryがtangential処理を無効化したときは従来経路へ戻る。

このbranchは著者が選択するための**統合候補**であり、固定publication solverや本家Athena++には統合していない。専有1ノードでの最終binary比較を追加した結果、guard有効時には同条件の既定方式よりsolver区間が約18%長かった。精度と頑健性の候補として保持するが、性能向上を理由とする既定化は勧めない。以前のP-test-a同一ノード対比較ジョブ `364805` はXDが「Node is shared」と通知したため、探索的な結果として残す。

## 変更の要点

- `NRFLD`（MeshBlockごとに一つ）に粗細faceごとの1 byte maskを持たせ、各 `LoadVariables()` の開始時に未決定へ戻す。初期化前、またはfine/coarse stateが正で有限となる前はmaskへ記録しない。restart/regridで生成されたblockは自分のmaskを持つ。
- 同じmask選択を非線形ghost、共通face moment、Schur correction/Jvに使う。高次側はcoarse面の接線二次値と法線二次ghostを使う。局所的に正値性が危ういときは、固定版の正値性ガード付き接線補間と法線一次ghostへ戻す。
- `static std::map` と全rank共有のcycle keyを削除した。map lookupとallocationを避け、OpenMPで別MeshBlockが同時に処理されても共有可変状態を持たない。
- 検証用pgenの拡張を含めた差分はsource 7ファイル、343行追加、26行削除。solverの既定値は変更していない。

## 実行条件とprovenance

- XD2000、1 node、MPI 32/112 ranks、double precision。通常build `mpicxx -O3 -std=c++11`、MPI/HDF5有効。OpenMP試験は `-fopenmp`、2 threads/rank。
- 最終のflag-cache付きnormal binary SHA-256: `6869bdba4ea86e214eb941b12e2bb2ad970b9a5acc53214c89177a776f0e71f8`、OpenMP buildは `e7f4422bc86ad5de70191a3e07a9753acf2a74a165278a91385c09faaa533294`。Jv補正後・flag-cache前のbinaryは `eaa592b139fa75bc4e031b89fe7379a07e6705b0f04a55b5a7acdb5`、Jv補正前の候補binaryは `f99996ef050f4fed2fe519b8c65b0f97c67a45fd723d03271e5a161a7eddb6eb`。変更sourceのSHAは `results/flagfast_source.sha256` と `results/jv_derivative_source.sha256`、補正前の個別source SHAは `results/release_source_files.sha256`。
- 原入力は `inputs/`、実行scriptはこのdirectory、各runの入力・環境・binary hash・全rankログ・HSTは `/mnt/d/output/simulation/wor216_guard_integration_20261215/release_logs/`。HDF、restart比較、4 step checkpointは同じraw directoryの `release_hdf/`、`release_restart_compare/`。XD原本は `/work/mizutaniks/wor216_guard_integration_20261215/`。
- 最終build `364793`、統合候補検証 `364796`、static/adaptive restart `364799`、真の2-thread OpenMP build/run `364817`、一定係数 `364804`、共通face flux監査 `364813`。全ジョブでrankログのfatal有無と実際の到達cycleを確認した。最初の試作pilotでは同名の誤った`coarse_u_`参照でsegfaultしたが、publication-base候補には含まない。112 ranks/64 blocksとなったadaptive試行 `364772` はMPIが終了コード0を返してもfatalだったため除外し、32 ranksで再実行した。OpenMP試行 `364800` は環境変数だけ2 threadsで、入力の`mesh/num_threads`が既定1だったため、2-thread検証から除外した。

## 数値回帰

詳細数値は `results/validation_summary.csv`、再生成は `analyze_release_validation.py`。

| 試験 | 到達 | 主な結果 |
|---|---:|---|
| static/adaptive startup | 1 step | 旧試作の未初期化cache回避版と全HDF値がbitwise一致 |
| 可変係数・variable limiter、central cube | 12 steps | 旧試作と全HDF値がbitwise一致。Er正、Er体積積分相対変動最大 `6.37e-16` |
| 一定係数・fixed limiter | 12 steps | 全solve収束。Er正、Er体積積分相対変動最大 `7.65e-16` |
| gas–radiation結合、adaptive | 12 steps | Er正。gas total energy + Er体積積分相対変動最大 `1.89e-16`、mass相対変動 `1.25e-15`。1回のstagnationをbackward retryが受理し、受理後の最大残差 `4.93e-12` |
| static restart | 12 steps | 4 step checkpointからの再開と直接計算が保存3時点すべてbitwise一致 |
| adaptive regrid/restart | 12 steps | MeshBlock数120→64に変化。再開と直接計算が保存3時点すべてbitwise一致 |
| OpenMP 2 threads/rank | 1 step | MPI 1 thread/rankの同一入力と全HDF値がbitwise一致 |
| default opt-in off | 12 steps | 固定版由来の現行stencil出力とbitwise一致 |
| 共通face flux | 1 step | 粗細面24組をsolver ledgerからpairing。最大絶対不一致 `2.58e-26`、最大face fluxで規格化した不一致 `1.23e-16`。有意な4面の最大相対不一致も `1.23e-16`。極小横方向fluxでは相対値を解釈しない |

一定/可変係数・coupledの全受理solveは収束した。coupledの一度のstagnationとaccepted backward retryを隠していない。過去のsharp Gaussian 32位置でguardが32/32完走した実験結果は先行証拠として保持するが、この新branchで32条件を再実行したとは主張しない。

## Jv差の原因

Jv補正前のfrozen-coefficient global Jv監査は、粗細面L2相対差 `5.3392956896e-7`。旧default/旧guardでも同じ値であり、新maskの回帰ではなかった。差が最大のfine-side faceでは高次guardが不許可となり、正値性用接線縮小率が `0.0942438725720793` から `0.0942438916290552` へ変化した。非線形残差をfinite differenceした値には縮小率の変化が含まれるが、従来のFGMRES actionは縮小率を固定していた。縮小率の変化から予測されるghostの差は `4.492514e-7`、実測は `4.492683e-7`。したがって原因は固定版から引き継いだ**正値性ガードのinexact linearization**だった。

安全側ghostは `g=(f+2(c+θT))/3`（`θ` は正値性用縮小率、`T` は接線offset）である。Jv補正ではactive limiter branchで `δ(θT)=θδT+Tδθ` を使用する。`θ=(1-32ε_machine)c/(-m)` の縮小領域では `m` が4 subfaceの最小offset、`c` がcoarse基準値であり、`δθ=(1-32ε_machine)[δc/(-m)+cδm/m²]`。分岐境界・同値の最小値では通常の微分は一意でないため、基底状態で選んだbranchを線形action内に固定する。変更はopt-in guarded fallbackの補正vectorだけに限定し、非線形残差とdefault経路を変えない。

XD job `364972`（build）、`364973`（global Jv）、`364974`（cube10/coupled/default off）、`364975`（sharp Gaussian）で確認した。粗細面7304 cellsのsmooth方向L2相対差は、摂動幅 `1e-4` で `5.339e-7 → 1.592e-12`。Newton方向では `1.156e-4 → 3.740e-11`。より小さい摂動幅では浮動小数点差分の丸め誤差が増える。CSVは `results/jv_derivative_trial/`、再生成は `analyze_jv_derivative_trial.py`、全rankログ・HDF・入力・binary hashは `/mnt/d/output/simulation/wor216_guard_jv_derivative_20261215/`。

Jv補正後のcube10/coupled/default offは全て12 steps完走し、比較したHDF全17 snapshotsが補正前候補とbitwise一致。cube10のEr体積積分最大相対変動は `6.37e-16`、coupledのgas+Er総エネルギーは `1.89e-16`。coupledは従来と同じaccepted backward retryを1回含む。sharp Gaussianも12/12 solve収束、Er正、Er保存変動 `6.37e-16`。これらの結果は修正の有効性を示すが、分岐点における厳密な微分可能性を保証するものではない。

## 探索的な速度対比較（XD job 364805）

同じ112 ranks、同じ入力、12 steps、各3回、古い`std::map`試作と**Jv補正前の**MeshBlock maskを交互に測定した。全6 runが12 step到達、各12回のNewton solveが収束した。詳細は `results/speed_screen.csv`、再生成は `analyze_release_speed.py`、全rankログ・環境・binary/input SHAはrawの `release_speed/` にある。Jv補正後binaryの性能値ではない。

| 方式 | 総wall time 3回 [s] | 中央値 [s] | rank 0 CPU time中央値 [s] |
|---|---|---:|---:|
| 古いmap試作 | 27.69, 22.01, 21.21 | 22.01 | 7.06 |
| MeshBlock mask候補 | 25.17, 27.25, 25.16 | 25.17 | 10.51 |

ペアのmask/map wall比は `0.909, 1.238, 1.186`（中央値 `1.186`）。この条件では高速化は確認できず、rank 0 CPU timeも候補の方が長い。CPU timeにはMPIの待機中消費も入り、共有ノード上の短い全実行時間には初期化・I/Oも含まれるため、補間方式の純粋なコスト比とは扱わない。性能を重視して既定化する前に、専有環境または非共有に近い条件でsolver区間を測る必要がある。

Jv補正後binaryを対象にした60-step・3ペアの追加screen（job `364983`）は全6 runが正常完了した。全runでNewton計120反復、FGMRES計600反復と等しい。旧map試作は `54.66, 53.01, 53.29 s`（中央値 `53.29 s`）、flag-cache前の候補は `73.52, 71.98, 71.73 s`（中央値 `71.98 s`）。ペアwall比の中央値は `1.346`。短い12-step screenのばらつきではなく、実際のホットパス回帰と判断した。CSVは `results/speed_screen60.csv`、rawは `release_speed60/`。

原因は`GuardedQuadraticInterface()`が、内側のface loopとKrylov actionから呼ばれるたびに`SharedCoeff()`と`TangentialReconstruction()`を通して複数の環境変数を読み直していたこと。旧試作のflag判定は初回値をキャッシュしていた。FLD constructorによる既定値設定後の不変な適用条件だけを静的にキャッシュし、full-solve retryで変わる`TangentialOverride()`は毎回読むようにした。この変更は補間式やmaskに触れない。

flag-cache前後を同じ60-step・3ペアで測ったXD job `364993` では、前が `73.24, 71.28, 70.48 s`（中央値 `71.28 s`）、後が `52.61, 50.99, 54.72 s`（中央値 `52.61 s`）。ペアwall比は `0.718, 0.715, 0.776`、中央値 `0.718`。両者の全3ペアで60-stepのNewton/FGMRESログが完全一致した。CSVは `results/flagfast_speed60.csv`、rawは `/mnt/d/output/simulation/wor216_guard_jv_derivative_20261215/flagfast_speed/`。別jobの旧map試作中央値 `53.29 s` と近いが、共有ノード計測であるため同等性能が確定したとは主張しない。

flag-cache最終版のXD job `364992`（build）、`364994`（global Jvとcoupled 12-step）の回帰はPASS。粗細面Jvの `1.592e-12` はflag-cache前と一致し、coupledのHDF全13 snapshotはbitwise一致した。追加job `364998` ではstatic/adaptiveの4-step checkpointからの再開と直接計算が、各3保存時点でbitwise一致。job `364999` では`mesh/num_threads=2`、`OMP_NUM_THREADS=2`、`-fopenmp`のOpenMP実行がMPI 1-threadの3保存時点とbitwise一致した。9組の照合CSVは `results/flagfast_exact_comparisons.csv`、再生成は `analyze_flagfast_final.py`。rawは `/mnt/d/output/simulation/wor216_guard_jv_derivative_20261215/flagfast_restart_static/`, `flagfast_restart_adaptive/`, `flagfast_omp2/`。

## 残余ゲート：full-solve fallback、専有ノード性能、collapse restart

### Full-solve retry経路（job `365070`）

最終binaryで `ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1` を指定し、`nr_max_iterations=1`、`failure_policy=warn_keep_old` によって意図的に一次solveを失敗させた。rank 0ログには `action=restart_without_tangential_reconstruction` が現れ、その後の再solveも `max_iterations`、`committed=0`、`two_point_latched=0` となった。これは**retry制御経路の発動確認だけ**である。未収束のまま警告付きで進んだ状態は物理的に有効な検証には含めない。再試行側だけが成功する実例は今回得られていない。rawは `/mnt/d/output/simulation/wor216_guard_jv_derivative_20261215/flagfast_retry_path/`、scriptは `xd_flagfast_retry_path.sbatch`。

### 専有1ノードのdefault/guard対比較（job `365071`）

最終optimized normal binaryを切替flagだけ変えて使用した。XD P-test-a、112 MPI ranks、`cpus-per-task=2`、`mem=450G`。Slurmはnode exclusiveと通知し、割当CPU 224/ノード総CPU 224を記録した。後続のsolver区間jobも同じnode `cnb537` を使用した。60 steps、3組交互実行、各runの全60 solve収束、full-solve retryなし。各runでNewton 120、FGMRESはdefault 606、guard 600。初期化・I/Oを含む総wall timeは次のとおり。

| 方式 | 3回の総wall time [s] | 中央値 [s] |
|---|---|---:|
| default | 25.77, 23.98, 23.73 | 23.98 |
| guard | 26.60, 26.37, 26.52 | 26.52 |

ペアのguard/default比は `1.032, 1.100, 1.118`、中央値 `1.100`。この比は初期化・I/Oを含むためsolver固有の差ではない。CSV `results/fullnode_default_guard60.csv`、再生成 `analyze_release_speed.py --steps 60 --modes default guard`、raw `fullnode_ab/`。

### Warm-up除外のsolver区間（job `365080`）

同じ最終binaryと同じノード配置で組み込み`PerformanceTimer`を有効にし、5 stepsのwarm-up後に55 stepsを計測した。各rankのMPI wall clockを保存し、**112 rank中の最大値**をcritical pathとして採用した。全runの全60 solve収束、Newton/FGMRES回数は上記と同じ。計測器が入るため、上記総wall値とは直接比較しない。

| 方式 | 55-step critical wall [s] | 55-step critical FLD solve [s] | FLD solveのwall割合 |
|---|---|---|---:|
| default | 12.849, 12.964, 12.816 | 11.992, 12.084, 11.954 | 約93.3% |
| guard | 15.037, 15.077, 14.952 | 14.223, 14.268, 14.148 | 約94.6% |

ペア比の中央値は計測step全体で `1.167`、FLD solve単独で `1.183`。guardのFGMRES反復が6回少なくてもsolverが遅いので、反復回数の増加が主因ではない。ソース上、guardを有効にすると `SyncCorrectionFaceMoments()` が全cell・6 faceを走査し、interface momentの通信も実行する（defaultの `CenteredFaceTrial` 無効時には早期return）。この追加処理と高次stencil評価がコストの候補だが、個別の時間寄与は今回の計測だけでは確定しない。CSV `results/solver_default_guard55.csv`、再生成 `analyze_solver_ab.py`、各rank JSON・全rankログ・入力・ハッシュ・Slurm記録はrawの `solver_ab_v2/` に保存した。

### Archived collapse checkpointの短時間gate（build job `365075`、run job `365079`）

WOR-124のcycle 22553 checkpointから、固定publication sourceとguard候補sourceを同じmaterial EOS/opacity、128 ranks/2 nodes、同じbuild条件で別々に1 step再開した。両者ともcycle 22554に到達し、Newton 2回で収束。FGMRESは固定版が合計3回、候補が4回。候補の最後のnonlinear L2残差は `1.57e-10`、固定版は `1.04e-11`。rank 0ログにfull-solve fallback、fatal、負値opacity診断はない。pgenのhistory登録順に照合すると、gas mass、`rho_max=0.03086022415740138`、`Tgas_max=38124.93228234521` は同値。`Er_min` の相対差は `7.53e-12`、gas internal energyは `6.08e-11`、total radiation energyは `1.67e-9`。実行wall time `108.66` 対 `106.77 s` は一回のrestart・output込みで、性能比較には使わない。

元checkpointはpublication固定版とは異なる旧source `b669a8b3` で作成された。そのためこの試験はcheckpointの読み込みと短時間の収束性gateであり、旧計算の数値軌道の再現性を立証しない。結果は `results/collapse_one_step_gate.csv`、再生成 `analyze_collapse_gate.py`。raw原本はXD `/work/mizutaniks/wor216_guard_collapse_gate_20261215/`、ローカルには1.5 GBの出力restartを除いた全ログ、HST、hash、build・Slurm記録を `/mnt/d/output/simulation/wor216_guard_collapse_gate_20261215/` に保存。再現scriptは `xd_collapse_gate_build.sbatch` と `xd_collapse_gate_one_step.sbatch`。初回build job `365074` はmodule環境、初回run job `365077` はrestartに存在しないparameterをコマンドラインから指定したためfatalで除外した。成功runは修正後の `365079` のみ。

## 採用判断までに残る点

1. 専有1ノードでguardのFLD solve区間が約18%長い。精度との交換条件として評価し、最速を目的とする統合では既定化しない。次に性能を改善するなら、共通face moment処理の追加通信と全cell走査を個別に計測してから最小限の修正を検討する。
2. 本候補を独立draft PRで著者に提示する。production defaultへの切替、publication branchへのmergeは著者判断とする。
3. Archived WOR-124 c22553 checkpointからの1-step再開は固定版と候補版の両方で通過した。ただし長時間のcollapse回帰と、旧source系列との数値軌道の比較は未実施。
4. maskは一つの非線形solve内で凍結するため、初期状態のlocal ghost正値性判定が全Newton中間反復の正値性を数学的に保証するわけではない。line search、positivity floor、retryを含むsolver全体の頑健性として評価する。
5. full-solve tangential fallbackの制御経路は意図的な失敗runで発動を確認した。再試行が収束し有効なstepをcommitするケースは未検証。coupled runのaccepted backward retryは別の機構であり、この代用にしない。
