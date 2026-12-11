# SQUID運用担当への送信用文面（2026-12-11）

この文面は未送信。氏名・メールアドレス・所属はフォームで利用者本人が入力する。

## 件名

SQUID CPUジョブの多数rank実行で、Athena++と独立MPI試験にallocation依存の停止が発生

## 本文

大阪大学D3センター SQUIDご担当者様

2026年12月11日、SQUIDの汎用CPUノードでIntel MPIを用いたジョブについて、割当によって計算が進まない事象があり、原因の切り分け方法をご相談します。利用者番号はu6c645、グループはK2513です。共通作業ディレクトリは `/sqfs/work/K2513/u6c645/wor229_20261210` です。主に `BaseCPU/2025` の Intel oneAPI 2023.2 / Intel MPI 2021.11、`mpirun -hostfile "$PBS_NODEFILE"`、1 MPI rank/物理コア、`OMP_NUM_THREADS=1`、`I_MPI_PIN_DOMAIN=core` を使用しています。

**1. Athena++のHD計算で起きる事象**

固定した同一実行ファイル・入力で、64ノード・4,864 rankは完了します。しかし128ノード・9,728 rankのジョブ `1880940.sqd` では全rankの起動記録があるまま最初の時間ステップが完了せず、約38.6分で取り消しました。当時採取したrank 0のスタックは `Mesh::Initialize()` 末尾から呼ばれる4実数の `MPI_Allreduce(MPI_MIN)` 内でした。ほかのrankが全員そこへ到達したかは分かりません。スケジューラの総メモリ使用量表示は約1.87 TB（平均約15 GB/ノード）で、ノードごとの瞬間最大値は取得していません。

「4,864 rankを超えると必ず停止する」わけではありません。65ノード・4,875 rank・4,875 MeshBlockの2-step HD試験 `1882053.sqd` は全rankの性能記録を出して完了しました。一方、同じbinary/input、rank数、MeshBlock形状、`-ppn 76` の別allocation `1882062.sqd` では、同じ設定の2回がともに90秒の試験上限内に完了せず、全rankの起動記録のみが残りました。後者では `-ppn 76→75→75→76` の交互実行4回すべてが上限に達しました。65ノード試験では停止箇所のスタックを採取しておらず、128ノードと同じ場所で待っているとは断定できません。

**2. Athena++を使わない小さなMPIプログラムで起きる事象**

4 doubleの `MPI_Allreduce(MPI_MIN)` と `MPI_Finalize` を行う最小プログラムを、128ノード・9,728 rankで実行しました。`1881154.sqd`（SQUID-H）ではrank 0がAllreduce完了を約4.70秒で表示しましたが、全体がFinalizeを終えず5分の上限に達しました。同じソース・同じ実行ファイルSHAの `1881967.sqd`（通常SQUID）ではrank 0のAllreduce完了表示が出ないまま180秒で停止しました。

その後、同じ128ノードallocationの `1882079.sqd` で「段階表示版→最小版→最小版→段階表示版」を実行したところ、**先ほどの最小版と同一の実行ファイルが2回とも正常終了**しました。段階表示版は2回とも75秒で停止し、rank 0の表示は一度目がMPI_Init後・Allreduce完了前、二度目がAllreduce完了後・Barrier完了前でした。段階表示版が別allocationで正常終了した例もあります。rank 0以外の進行位置は記録できていません。小プログラムの停止とAthena++の停止が同じ原因かどうかも未確定です。

お手数ですが、成功ジョブと停止ジョブのノード配置・ノード状態、およびIntel MPI/Hydra、OFI/libfabric、通信ネットワーク、スケジューラ側のログに差がないか確認いただけますでしょうか。特に `1882053.sqd` と `1882062.sqd` の比較、および同一allocation内で成否が分かれた `1882079.sqd` についてご助言いただけると助かります。また、集団通信に到達していないrankを特定する、SQUIDで推奨される低負荷な診断方法があれば教えてください。現時点で特定ノード、メモリ不足、MPI実装の不具合を原因と断定していません。

Athena++の固定版はcommit `54494e9ee31c8abf87e2a7b9429748516383dd5d`、HD実行ファイルSHA-256は `44d6528d984b993efe80e7c66b116e8e81d93082a87daff5aee9141700544a4b` です。ジョブスクリプトと標準出力・標準エラーは、上記共通作業ディレクトリからの相対パスで以下です。

- `1880940.sqd`: `run_full76_n128.pbs`; `full76_n128_0:1880940.sqd/hd/stdout.log` / `full76_n128_0:1880940.sqd/hd/stderr.log`
- `1882053.sqd`: `run_above_ppn76_n65.pbs`; `above_ppn76_n65_0:1882053.sqd/stdout.log` / `above_ppn76_n65_0:1882053.sqd/stderr.log`
- `1882062.sqd`: `run_ppn_abba_n65.pbs`; `ppn_abba_n65_0:1882062.sqd/b1_ppn76/stdout.log` / `ppn_abba_n65_0:1882062.sqd/b1_ppn76/stderr.log`（ほかの3実行は同job下の`a1_ppn75`, `a2_ppn75`, `b2_ppn76`）
- `1881154.sqd`: `run_allreduce_min_probe_n128_high.pbs`; `allreduce_min_probe_n128_0:1881154.sqd/stdout.log` / `allreduce_min_probe_n128_0:1881154.sqd/stderr.log`
- `1881967.sqd`: `run_allreduce_min_normal_capped_n128.pbs`; `allreduce_min_normal_n128_0:1881967.sqd/stdout.log` / `allreduce_min_normal_n128_0:1881967.sqd/stderr.log`
- `1882079.sqd`: `run_mpi_code_abba_n128.pbs`; `mpi_code_abba_n128_0:1882079.sqd/b1_staged/stdout.log` / `mpi_code_abba_n128_0:1882079.sqd/b1_staged/stderr.log`（ほかの3実行は同job下の`a1_minimal`, `a2_minimal`, `b2_staged`）

PBSスクリプト自身の標準出力・標準エラーは、共通作業ディレクトリの各 `*.pbs.o<ジョブ番号>`、`*.pbs.e<ジョブ番号>` です。再現用の小プログラムのソース `allreduce_min_probe.cpp` と `mpi_stage_probe.cpp`、各jobのnodefile、module一覧、実行ファイルSHAも同ディレクトリに保存しています。必要であれば、ほかの試験のジョブIDとログも共有します。

どうぞよろしくお願いいたします。

## 手元の補足資料（送信本文には不要）

- 詳細な全試験表と制約: `rank_boundary_investigation_20261211.md`
- ログarchiveとSHA: `results/raw/rank_boundary_SHA256SUMS`
- 従来の長い問い合わせ下書き: `squid_operator_report_20261211.md`
- 128-node旧ジョブ `1880940.sqd` のスタックは当時の調査メモに記録したが、スタック出力ファイルは確認できていない。本文では観測として扱い、全rankがAllreduceへ到達した根拠とはしていない。
