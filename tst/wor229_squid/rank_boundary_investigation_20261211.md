# 4,864-rank境界と小MPIプログラムの再現性調査（2026-12-11）

## 結論

**4,864 rankを超えるとAthena++が必ず失敗する、という閾値説は否定された。** 固定論文版HDの65ノード・4,875 rank・4,875 MeshBlockの2-step gateは`1882053.sqd`で完了し、全4,875 rankのperformance JSONがある。一方、同じrank数、MeshBlock形状、`-ppn 76`でも別allocationの`1882062.sqd`では2回とも90秒以内に進まなかった。現時点の主な観測は**allocation依存の完了/停止**であり、rank数、`-ppn`、mesh形状のいずれか一つに原因を帰すことはできない。

独立MPIでも、以前停止した最小プログラムの**同じソース・同じ実行ファイルSHA**が今回の128ノード・9,728 rank同一allocation内で2回正常終了した。段階表示版は同allocationで2回停止した。一度はrank 0が`MPI_Init`を抜けてから`MPI_Allreduce`完了表示の前、もう一度は`MPI_Allreduce`完了表示後、`MPI_Barrier`完了表示の前で止まった。よって「以前の小プログラムは常に失敗し、新しい小プログラムは常に成功」という説明も成立しない。

## 固定ソースAthena++ HD、65ノード短時間試験

全試験は固定publication sourceのHD実行ファイルSHA-256 `44d6528d984b993efe80e7c66b116e8e81d93082a87daff5aee9141700544a4b`と入力SHA-256 `36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`を使用。1 warm-up + 1 timed step、各rankのMeshBlockは64³セル、通常`SQUID`クラス。`PASS`はHDがcycle limitで終了し、要求rank数のplacementとperformance JSONを確認した場合のみ。`FAIL`は全rank配置後、内側の90/120秒上限で終了しperformance JSONが0だった場合であり、有限時間内の停止であって無限時間の失敗を証明するものではない。

| Job | 順序 | ranks | `-ppn` | active nodes | blocks | 結果 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `1882039.sqd` | control | 4,864 | 75 | 65（最終ノード64rank） | 19×16×16=4,864 | PASS、約11秒 |
| 同上 | above | 4,875 | 75 | 65 | 13×15×25=4,875 | 120秒timeout、placement 4,875、performance 0 |
| 同上 | fixed mesh | 4,864 | 75 | 65（最終ノード64rank） | 13×15×25=4,875 | 120秒timeout、placement 4,864、performance 0 |
| `1882049.sqd` | fixed mesh | 4,864 | 76 | 64（65ノード確保） | 13×15×25=4,875 | PASS、約11秒 |
| `1882053.sqd` | above | **4,875** | 76 | 65（最終ノード11rank） | 13×15×25=4,875 | **PASS**、約11秒、performance 4,875 |
| `1882062.sqd` | B1 | 4,875 | 76 | 65 | 13×15×25=4,875 | 90秒timeout、placement 4,875、performance 0 |
| 同上 | A1, A2 | 4,875 | 75 | 65 | 同上 | 2回とも90秒timeout、performance 0 |
| 同上 | B2 | 4,875 | 76 | 65 | 同上 | 90秒timeout、performance 0 |

`1882062.sqd`は**76→75→75→76**を同じ65ノードallocationで交互実行した。4回とも止まり、単一allocation内の`-ppn`差だけでは説明できなかった。`1882053.sqd`と`1882062.sqd`は同じ`-ppn 76`、rank数、mesh、binary/inputで異なる結果を出した。両allocationのnodefile集合には55/65ノードの重なりがあり、ホスト構成と順序は異なる。`cpu4819`は`1882039`/`1882062`の停止allocationに含まれ、`1882049`/`1882053`の成功allocationに含まれなかった。ただし`1882039`の4,864-block対照は`cpu4819`を使用して成功したため、このホストが原因とは断定できない。配置ファイルは各rankごとにSQUID上に保持している。

これらは2-step HD gateであり、MHD/MHD+FLDの90-stepスケーリングが4,875 rankで安定に完了することは示さない。論文図には従来どおり1–64ノードの有効な反復結果のみを使う。

## 独立MPIプログラム、128ノード・9,728 rank

`allreduce_min_probe.cpp`は`MPI_Init`、4 doubleの`MPI_Allreduce(MPI_MIN)`、`MPI_Finalize`のみ。`mpi_stage_probe.cpp`はrank 0の段階表示と`MPI_Barrier`を加えたもの。すべて`BaseCPU/2025`、Intel MPI、`-ppn 76`。`1881861.sqd`だけは既定のAllreduce選択で、そのほかのこの表のジョブは`I_MPI_ADJUST_ALLREDUCE=1`。最小プログラムの実行ファイルSHAは、以前の停止ジョブ`1881154.sqd`、通常クラス再試験`1881967.sqd`、今回の`1882079.sqd`で同じ`192592979c15389005a94b236865dc0395c888c07d7180e6f6eaab8ac577bea4`。段階表示版も以前の成功ジョブと今回で同じ実行ファイルSHA `9d94aff29c3d98b21b589f631a237582e4fb92f4323f9beea2983b2e7c5257c5`。

| Job | class / allocation | プログラム | 結果 |
| --- | --- | --- | --- |
| `1881154.sqd` | `SQUID-H` | 最小 | rank 0のAllreduceは4.70秒で完了表示、ジョブは`MPI_Finalize`中に5分上限 |
| `1881967.sqd` | 通常`SQUID` | 同じ最小binary | rank 0のAllreduce完了表示なし、180秒timeout |
| `1881861.sqd`, `1881964.sqd` | 通常`SQUID`、別allocation | 段階表示版 | いずれもInit→Allreduce→Barrier→Finalizeが完了 |
| `1882079.sqd` B1 | 通常`SQUID`、同一allocation | 段階表示版 | Init表示後に75秒timeout、Allreduce完了表示なし |
| 同上 A1, A2 | 同上 | **同じ最小binary** | **2回ともPASS**、Allreduceはrank 0で各約0.77秒、Finalizeも完了 |
| 同上 B2 | 同上 | 段階表示版 | Allreduce完了表示（約0.61秒）後に75秒timeout、Barrier完了表示なし |

`1882079.sqd`は**段階表示→最小→最小→段階表示**を同一allocation内で行った。B2のrank 0はBarrierに入ってから待っている可能性が高いが、他rank全員がそのBarrierまで到達した証拠はない。B1ではBarrier以前の段階で止まっているので、追加Barrierのみを唯一の原因とは言えない。最初のランチャー起動とその後の起動ではMPI/fabric状態も異なりうるが、今回だけでcold-startが原因とは断定できない。

## 資源と次の切り分け

今回新規投入した65ノード4件と128ノード1件の内部測定elapsedを積算すると**約17.77 node-hour**。これはセンターの確定ポイント課金値ではなく、キュー待機時間を含めない。各PBS jobには90/120/75秒の内側の上限を設け、終了後のcleanup中も不要なjobは取消した。停止した測定は性能CSVに混ぜず、失敗として記録した。

次の優先順位は以下。追加の大規模90-step測定は、短時間gateが複数allocationで安定に完了するまで保留する。

1. 運用担当に、成功`1882053`と停止`1882039`/`1882062`のノード・fabric・Intel MPI/Hydraログの差、`cpu4819`を含む配置の状態を照会する。ホスト相関は仮説として伝え、障害ノードと断定しない。
2. 追加のMPI切り分けを行うなら、段階表示版から`MPI_Barrier`のみを外した版を同一allocationで交互実行し、`MPI_Init`/Allreduce/Finalizeの各段階を全rankについて軽量に記録する。rank 0の表示のみでは他rankが集団通信に到達したか判別できない。
3. Athena++側では診断用別ビルドで`Mesh::Initialize()`末尾の`MPI_Allreduce`前後を各rankで記録する。数値コードの修正や本番binary置換は行わず、失敗時の停止段階を特定する。
4. 4,875-rank HD gateの成功が別allocationでも再現するかを確認してから、必要な場合だけ90-step HD→MHD→MHD+FLDへ進む。成功例1件を安定なスケーリング結果とは扱わない。

## 証拠ファイル

SQUID作業ディレクトリは`/sqfs/work/K2513/u6c645/wor229_20261210`。各job内の全rank placement/performanceはそこで保持する。ローカルの`results/raw/`に短いreceiptを保存（大半のplacement/performance rankファイルはSQUID側に残す）：

- `allreduce_min_normal_1881967_raw.tar.gz`
- `rank_boundary_n65_1882039_receipt.tar.gz`
- `fixedmesh_ppn76_n65_1882049_receipt.tar.gz`
- `above_ppn76_n65_1882053_receipt.tar.gz`
- `ppn_abba_n65_1882062_receipt.tar.gz`
- `mpi_code_abba_n128_1882079_raw.tar.gz`

`rank_boundary_SHA256SUMS`にこれら6 archiveのSHA-256を保存した。

再実行スクリプトは同ディレクトリの`run_rank_boundary_n65.pbs`、`run_fixedmesh_ppn76_n65.pbs`、`run_above_ppn76_n65.pbs`、`run_ppn_abba_n65.pbs`、`run_mpi_code_abba_n128.pbs`。いずれも固定Athena++ sourceとproduction defaultを変更しない。
