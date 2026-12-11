# SQUID運用担当への問い合わせ案（2026-12-11）

短い送信用本文は `squid_support_submission_20261211.md`。この文書は背景を含む詳細版。

提出先は[大阪大学D3センターの問い合わせフォーム](https://www.hpc.cmc.osaka-u.ac.jp/support/contact/auto_form/)です。フォームはジョブスクリプト、ジョブID、標準出力・標準エラーの保存先を求めています。**この文書は下書きであり、センターには送信していません。**

## 件名案

SQUID汎用CPUノードの128ノードMPIジョブで条件依存の停止が発生する件

## 本文案

SQUIDの汎用CPUノードでIntel MPIを使うジョブについて、128ノードで通信または終了処理が進まない事象を調査しています。利用者番号は`u6c645`、グループは`K2513`です。`BaseCPU/2025`のIntel oneAPI 2023.2/Intel MPI 2021.11を使用し、PBSジョブクラス`SQUID`（特記した1件のみ`SQUID-H`）、`-hostfile "$PBS_NODEFILE" -ppn 76`、`OMP_NUM_THREADS=1`、`I_MPI_PIN=1`、`I_MPI_PIN_DOMAIN=core`で実行しています。

Athena++のHD計算は64ノード・4,864 rankでは完了しますが、128ノード・9,728 rankのジョブ`1880940.sqd`は全rankの起動記録があるまま最初の時間ステップに進まず、約38.6分後に取消しました。採取したrank 0のスタックは`Mesh::Initialize()`末尾の4実数`MPI_Allreduce(MPI_MIN)`内でした。`I_MPI_ADJUST_ALLREDUCE=1`にした短いHDジョブ`1881097.sqd`も同様に進みませんでした。このスタック1件だけでは、全rankが同じ集団通信に到達したか、MPI自身が原因かは確定できません。

Athena++を使わない最小プログラム`allreduce_min_probe.cpp`でも、128ノード・9,728 rankのジョブ`1881154.sqd`でrank 0が4個のdoubleの`MPI_Allreduce(MPI_MIN)`成功を4.70秒で表示した後、5分のジョブ上限まで全体が終了せず、スケジューラ標準エラーに`Exceeded per-req elapse time limit`が記録されました。この試験は`SQUID-H`、`I_MPI_ADJUST_ALLREDUCE=1`で、当時のrank 0スタックは`MPI_Finalize()`内のOFI finalize hookから呼ばれたbroadcast receiveでした。rank 0以外の進行位置は記録しておらず、全rankがAllreduceを抜けたとは主張しません。

同じ問題を通常`SQUID`クラス・既定のAllreduce選択で切り分けるため、`mpi_stage_probe.cpp`でrank 0の`MPI_Init`後、`MPI_Allreduce`後、`MPI_Barrier`後、`MPI_Finalize`後に明示的な出力を行いました。64ノード・4,864 rankの対照ジョブ`1881860.sqd`と128ノード・9,728 rankのジョブ`1881861.sqd`は、**両方とも全段階を正常に完了しました**。128ノードでのAllreduceは8.53秒でした。通常`SQUID`クラスで`I_MPI_ADJUST_ALLREDUCE=1`を加えた64ノード`1881963.sqd`と128ノード`1881964.sqd`も、両方とも全段階を正常に完了しました。したがって、単純なMPIジョブが128ノードで常に停止するわけではなく、Allreduce設定だけでも再現しません。このプログラムはAthena++、HDF5、入出力データを使用しません。ただし以前停止した独立ジョブ`1881154.sqd`とは`SQUID-H`クラスとノード配置が異なり、新プログラムには追加の`MPI_Barrier`があります。以前と同じ最小ソース・同じbinary SHAを通常`SQUID`クラスで再実行した`1881967.sqd`は180秒で停止しました。後続の同一allocation内の交互試験`1882079.sqd`では、その最小binaryが2回とも正常終了する一方、段階表示版が2回とも停止しました。一度はAllreduce完了表示前、もう一度はAllreduce完了表示後・Barrier完了表示前です。どちらのプログラムも常に成功または常に失敗するわけではありません。

別のAthena++短時間試験では、76 rank/nodeの64ノードは完了し、65ノード（4,940 rank）から96ノードまで試した各構成は全rank起動後に3分間進みませんでした。65ノードを確保して64ノード・4,864 rankだけを使用した対照試験は完了しています。64 rank/nodeにすると65ノード・4,160 rankは完了し、128ノード・8,192 rankの短時間HD試験は別allocationで2回とも進みませんでした。その後、**65ノード・4,875 rankのAthena++ HD短時間試験`1882053.sqd`が完了**したので、4,864 rankを超えると必ず停止するという閾値説は否定されました。ただし同じrank数、mesh、`-ppn 76`の別allocation`1882062.sqd`では2回停止し、allocation依存があります。詳細は`rank_boundary_investigation_20261211.md`にまとめました。

メモリ不足の兆候は見つかっていません。76 rank/nodeの完了済みMHD+FLDで、全rank最大RSSを76倍した保守的な上限は約74.5 GiB/ノードでした。128ノードのHD停止中のスケジューラ表示は総使用量約1.87 TB（平均約15 GB/ノード）で、通常CPUジョブの248 GB/ノード枠より低い値です。ただし、スケジューラ表示はノード別の瞬間最大値ではありません。

SQUID側で当該ジョブのMPI/Hydra、OFI/libfabric/InfiniBand、スケジューラの異常ログや、全rankの進行位置を確認する推奨方法をご教示いただけないでしょうか。`I_MPI_ADJUST_ALLREDUCE`と通常/高優先度ジョブクラスの影響も確認したいです。`SC64`と`SC128`の実行キューで、起動方式や通信fabric、ノード配置に違いがあるかも確認したいです。Athena++の128ノード以上の本測定は、短時間試験が完了するまで停止しています。

### 対象ジョブとファイル

共通作業ディレクトリ: `/sqfs/work/K2513/u6c645/wor229_20261210`

| ジョブID | 内容・結果 | ジョブスクリプト | ログディレクトリ |
| --- | --- | --- | --- |
| `1880940.sqd` | Athena++ HD、128ノード×76 rank、停止 | `run_full76_n128.pbs` | `full76_n128_0:1880940.sqd/hd` |
| `1881097.sqd` | Athena++ HD、調整したAllreduce、停止 | `run_full76_128_allreduce_probe.pbs` | `full76_n128_allreduce_probe_0:1881097.sqd` |
| `1881154.sqd` | 独立MPI、128ノード×76 rank、rank 0のAllreduce完了後にジョブ未終了 | `run_allreduce_min_probe_n128_high.pbs` | `allreduce_min_probe_n128_0:1881154.sqd` |
| `1881860.sqd` | 段階表示付き独立MPI、64ノード×76 rank、PASS | `run_mpi_stage_probe_n64.pbs` | `mpi_stage_probe_n64_0:1881860.sqd` |
| `1881861.sqd` | 段階表示付き独立MPI、128ノード×76 rank、既定MPIでPASS | `run_mpi_stage_probe_n128.pbs` | `mpi_stage_probe_n128_0:1881861.sqd` |
| `1881963.sqd` | 段階表示付き独立MPI、64ノード×76 rank、Allreduce設定を変更、PASS | `run_mpi_stage_probe_adjust_n64.pbs` | `mpi_stage_probe_n64_0:1881963.sqd` |
| `1881964.sqd` | 段階表示付き独立MPI、128ノード×76 rank、Allreduce設定を変更、PASS | `run_mpi_stage_probe_adjust_n128.pbs` | `mpi_stage_probe_n128_0:1881964.sqd` |
| `1881967.sqd` | 以前と同じ最小MPI binary、通常SQUIDクラスで180秒timeout | `run_allreduce_min_normal_capped_n128.pbs` | `allreduce_min_normal_n128_0:1881967.sqd` |
| `1882079.sqd` | 同一128ノードで段階表示→最小→最小→段階表示。最小2回PASS、段階表示2回timeout | `run_mpi_code_abba_n128.pbs` | `mpi_code_abba_n128_0:1882079.sqd` |
| `1882039.sqd` | 同一65ノードで4,864 rank/4,864 block PASS、4,875 rank/4,875 blockと4,864 rank/4,875 blockはtimeout | `run_rank_boundary_n65.pbs` | `rank_boundary_n65_0:1882039.sqd` |
| `1882049.sqd` | 4,864 rank/4,875 block、76 rank/nodeでPASS | `run_fixedmesh_ppn76_n65.pbs` | `fixedmesh_ppn76_n65_0:1882049.sqd` |
| `1882053.sqd` | **4,875 rank/4,875 block、76 rank/nodeでPASS** | `run_above_ppn76_n65.pbs` | `above_ppn76_n65_0:1882053.sqd` |
| `1882062.sqd` | 同一65ノードで76→75→75→76 rank/node、4回ともtimeout | `run_ppn_abba_n65.pbs` | `ppn_abba_n65_0:1882062.sqd` |
| `1881753.sqd` | Athena++ HD、65ノード×64 rank、PASS | `run_64rank_n65_probe.pbs` | `probe_64rank_n65_0:1881753.sqd` |
| `1881772.sqd`, `1881824.sqd` | Athena++ HD、128ノード×64 rank、2回ともtimeout | `run_64rank_series_probe_n128.pbs` | `series64_probe_n128_0:<jobid>.sqd` |

各ログディレクトリの`stdout.log`、`stderr.log`がアプリケーションの標準出力・標準エラーです。PBSのジョブスクリプト由来の出力は共通作業ディレクトリの`<script>.o<jobid>`と`<script>.e<jobid>`です。添付用の再現コードとジョブスクリプトは`mpi_stage_probe.cpp`、`run_mpi_stage_probe_body.sh`、`run_mpi_stage_probe_n64.pbs`、`run_mpi_stage_probe_n128.pbs`です。既存の最小再現は`allreduce_min_probe.cpp`と`run_allreduce_min_probe_n128_high.pbs`です。

## 補足・未確定点

- 2026年の[公式ジョブクラス表](https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/jobclass/)には64ノードの物理的境界はなく、CPUクラスタは513・513・494ノード単位と説明されています。実ジョブでは64ノードが`SC64`、65ノード以上が`SC128`に振り分けられました。65ノード確保・64ノード稼働の対照試験は`SC128`で成功したので、キュー名の変更だけでは説明できません。
- 過去のネットワーク障害告知を現在の障害原因として扱わないでください。センターの現行ログによる調査が必要です。
- 32ノードで一部遅い測定がありましたが、128ノードの進行停止と同じ原因かは不明です。この問い合わせでは別事象として扱います。
- 独立MPIの未終了ジョブ`1881154.sqd`は`SC128H`で`cpu55xx`～`cpu78xx`のノード群、新しい正常終了ジョブ`1881861.sqd`と`1881964.sqd`は`SC128`で`cpu01xx`～`cpu27xx`のノード群でした。各128ノードのnodefile集合に重なりはありません。キュー・時点・配置が同時に異なるので、この差だけで原因を決められません。
- 新しい段階表示付き独立MPIの4ジョブ（64/128ノード×既定/変更Allreduce設定）は同一の実行ファイルSHA-256 `9d94aff29c3d98b21b589f631a237582e4fb92f4323f9beea2983b2e7c5257c5`で、4件とも正常終了しました。
- 上記の`gdb`スタックは当時の調査メモに記録されていますが、スタック出力そのものの保存ファイルは確認できませんでした。再現性のある一次証拠としてはジョブID、標準出力・標準エラー、スケジューラ記録、再現ソースを優先してください。
