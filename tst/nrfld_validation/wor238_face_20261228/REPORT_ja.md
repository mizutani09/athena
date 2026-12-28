# WOR-238 検証報告（2026-12-28）

**更新:** 係数を所有セルからghostへ同期する案を実装し、B/Dとの128格子比較まで行った。境界特例をなくす観点での最新の判断は [FOLLOWUP_ja.md](FOLLOWUP_ja.md) を参照。この文書の「暫定推奨」は追検証前の判断である。

**その後の実装:** [D_SELECTION_ja.md](D_SELECTION_ja.md) でDを独立ブランチの既定値に採用した。以下の「既定A」はこの報告時点の履歴である。

## 範囲と来歴

- 基準ソースは `mizutani09/athena` の `54494e9ee31c8abf87e2a7b9429748516383dd5d`。独立ブランチは `codex/wor238-face-closure-20261228`。`main`、論文、陽的面係数の標準選択 A、および陰的拡散・drift の式を変更していない。
- 比較は A（現行の内部左右再構成＋ブロック端平均）、B（全ての面で隣接係数平均）、C（全ての面で係数左右再構成）、D（同じ面 `E_f`、`sigma_R,f`、法線・接線勾配から `R_f` と λ・χ・ζ を直接計算）、D_normal_only（接線勾配を省略）とした。切替は診断ブランチ専用の `fld/wor238_face_method`。既定値 A。
- XD の進行管理は一つの対話 SSH セッションで行った。成功した Slurm job は 375726、375734、375741、375743（いずれも `COMPLETED 0:0`）。初回の環境設定失敗 job 375713/375718/375722/375723 と、粗格子のランク数がブロック数を超えた job 375740 は科学結果に含めない。
- XD のx方向系列は source `19022d88f17cd0e29e85cf8b3910f38323c314b0`、バイナリ SHA-256 `25c987e0108fb2616de6d34244e4868542adb7880d46c47f0671ba45f1d3ba58`。斜め・解像度系列は同じ計算コードを含む source `8904810746872b99238df3b237861791f426858a` 以降、バイナリ SHA-256 `0247c9e0d7df5b320434ef17b74dd6e89fcb5e2659c51bb7c642cb846dad9571`。Intel MPI、parallel HDF5、倍精度 HDF5、PPM、`NGHOST=4`。局所 ghost 専用診断のバイナリ SHA-256 は `34b96b821d2e1cfaa5fbd721f0383da49ff43c02eb9a053b34492595b4382742`。

## 同期・再構成の調査

`SRC_TERM` による輻射場更新後、標準の implicit mixed-frame drift 経路は `SEND_FLDADV` / `SETB_FLDADV`、物理境界、必要な prolongation を経て次 stage の hydro flux 計算へ進む。hydro flux では `UpdateOpacity` が局所の密度 ghost を使って `sigma_R` を更新し、次に `CalculateRadiationFaceStates` が同期済み `E_rad` と `sigma_R` から係数を計算する。係数そのものは通信されない。同一 level の cell-centered face/edge/corner 通信は `NGHOST` 層を運ぶ。現行 A はブロック端で λ・ζ だけを隣接セル平均に上書きするため、`NGHOST` の増加だけでは内部面との差はなくならない。

PPM、`NGHOST=4`、16³ セル、8ブロックの凍結解析場で、初回 stage の ghost と所有 active セルを周期座標で照合した。2 rank と8 rankの両方で、face・edge・corner の各分類を含み、`E_rad` と `sigma_R` は第1～4層それぞれ合計28,672件、λ・ζ は計算される第1～3層それぞれ17,856件を比較した。全て所有値と17桁CSV精度で一致し、最大絶対差0だった。4層目の λ・ζ は再構成に不要で計算していない。`ghost_summary.csv` は層、外側軸数、同一/別 rank 別の件数と最大差を保持する。これは初回 stage・周期・同一 level の確認であり、全stageとAMRの直接観測ではない。

初回再構成値・Godunov流束は、16³ の1ブロック/8ブロック、2/8 rank、PLM `NGHOST=3` と PPM `NGHOST=4` で比較した。1536個の共有物理面を両ブロックの同じ向きの L 同士、R 同士で照合すると、全方法で `E_r`、λ、ζが17桁CSV精度で一致。PPMの質量、3成分運動量、ガス全エネルギー、輻射移流の補正前流束も全方法で一致した。一方、同じ面がブロック内部になる場合、A の最大 λ 差は xで0.0348818、yで0.0367133。初回の質量・運動量・ガスエネルギー・輻射移流流束の最大差は順に0.0060492、0.0084743、0.0160967、0.0021945（コード単位）。B/C/Dは出力精度で分割非依存だった。これは共有面両側の不一致ではなく、A の面種類による定義差である。初回診断のCSVは `actual_frozen_summary.csv`、`actual_frozen_ppm_summary.csv`、`shared_flux_summary.csv`。

## 発展を止めた解析的輻射場

`E=exp[0.4 sin(2π(k_x x+k_y y)+0.31)]` と一定 `sigma_R`。8×8 Gauss-Legendre 積分のセル平均から面係数を作り、面中心の解析値 `R=Rmax |cos(phase)|`、`λ=(2+R)/(6+3R+R²)`、`χ=λ+(λR)²`、`ζ=(3−χ)/2` と独立比較した。24/48/96/192²、Rmax=10⁻³/1/3/100、法線/接線/斜め3:4、x/y面、面全体・ブロック境界・内部、L/R別の L1/L∞ が `frozen_plm.csv` にある。これは別実装の均一Cartesian PLM stencil試験であり、MPI実行と混同しない。

斜め3:4、xブロック境界の λ L1（L側、Dは共通値）:

| Rmax | N | A | B | C | D | D_normal_only |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 96 | 1.803e-3 | 1.803e-3 | 1.649e-3 | 1.175e-3 | 3.520e-2 |
| 3 | 192 | 4.56e-4 | 4.56e-4 | 3.52e-4 | 2.95e-4 | 3.49e-2 |
| 100 | 96 | 7.05e-3 | 7.05e-3 | 7.07e-3 | 3.57e-4 | 1.50e-2 |
| 100 | 192 | 5.19e-3 | 5.19e-3 | 5.13e-3 | 8.65e-5 | 1.39e-2 |

Rmax=3の96→192では A/B 約1.98次、C 約2.23次、D 約2.00次。Rmax=100では A/C の誤差はまだ緩やかにしか減らず、Dは約2.05次。A/Cの漸近次数は確定しない。接線のみの局所場で R=3 の正しい λ=5/24、ζ=461/384 に対し、法線勾配のみなら λ=1/3、ζ=4/3 となる。法線拡散流束がゼロでも、非ゼロの法線速度を与えた陽的移流係数は異なる。`frozen_oblique_convergence.png` が収束図。

## 時間発展

同一バイナリで A/B/C/D、64×32×32 の x方向および斜めの平滑・周期Gaussian pulseを発展させた。PPM、CFL=0.002、物理的な輻射力・仕事と mixed-frame transport を有効にし、ログの `source_force=1 mixed_frame_source=1 mixed_frame_transport=1 include_radiation_force=1 riemann_pressure=1` を確認した。Rmax≈3と100の初期 λ_min は x方向でそれぞれ0.20882、0.009941。`t=1e-4` と `4e-4` はコード時間であり、後者では場がかなり拡散して λ が1/3に近づく。比較は同じ物理時刻・同じ格子で行った。

斜め64×32×32、`t=1e-4` の密度 L1差を**各ケースの密度空間変動幅**で割った値:

| 条件 | Aのblock32対block16 | B/C/Dの同分割差 | 同じblock16のA対D |
|---|---:|---:|---:|
| Rmax≈3 | 0.001204 | 0（密度出力精度） | 0.02882 |
| Rmax≈100 | 0.001016 | D: 0 | 0.02589 |

密度変動幅が小さいため、この規格化値だけを物理誤差とみなさない。Rmax≈100では A の密度最小値1.19983089、Dは1.19999991で、背景値1.2との差がAで大きい。Rmax≈3では A と C の密度最小値はともに約1.19999608、B と D は約1.19999991。A/Cの左右別係数とB/Dの面共通係数という違いに整合するが、厳密な時間発展解がないため因果・物理精度の確定ではない。全ケースで密度・輻射エネルギーは正、Newton失敗0。質量の相対保存誤差はおおむね6e-16以下、全エネルギーはR≈3で丸め誤差水準、R≈100で最大約1.1e-12。高Rでは拡散・陰解法由来の誤差との切分けが未了。

解像度系列はブロック境界の**物理位置を固定**し、N=32/64/128のx方向セル数に対してブロック幅を8/16/32とした。x,y,zの全方向を同時に2倍にし、全3D HDF5を積分した。同一方法の粗格子解と1段細かい解を粗格子へ体積平均した密度 L1差（コード単位）は次の通り。これは自己収束指標であって厳密解への誤差ではない。

| 条件 | A 32→64 | A 64→128 | D 32→64 | D 64→128 |
|---|---:|---:|---:|---:|
| Rmax≈3, t=1e-4 | 1.143e-6 | 2.068e-7 | 2.911e-7 | 6.448e-9 |
| Rmax≈100, t=1e-4 | 4.208e-6 | 5.222e-6 | 2.281e-7 | 5.622e-9 |

Dの密度自己収束はこの系列でAより良好、AのRmax≈100は64→128で改善しなかった。輻射エネルギーの解像度差はA/Dでほぼ同程度であり、Dの改善を輻射場全体に一般化しない。初期から `t=1e-4` の高R場は急速に厚い側へ移行するため、薄い領域の長期安定性も未立証。`xd_results/xd_convergence_comparison.csv` と `xd_convergence.png` に詳細がある。固定limiter・λ=1/3 の局所回帰では A/D の最終HDF出力は全変数で完全一致した。

## 解釈、費用、判断

- A は共有面左右で整合し、周期系の質量・エネルギー収支を保つ。ただし内部とブロック端でλ・ζの定義が変わり、ブロック分割依存が残る。これは WOR-118 の共有面質量流束不一致とは別の現象。
- B は一様な面定義で分割非依存、追加ghost不要。滑らかな解析場では概ね2次だが、Rmax=100の急峻な斜め遷移では D の面係数誤差が著しく小さい。
- C は追加 `E_rad` ghost が必要で、PPMでは通常3層に対して4層、PLMでは通常2層に対して3層。全配列が立方体で確保されると仮定したブロック16の外形セル数はPPMで `(24/22)^3≈1.30` 倍、PLMで `(22/20)^3≈1.33` 倍。ただし実メモリ・通信バイト数の測定ではない。C は分割非依存だが、左右で異なる係数をHLLCへ渡す性質は残る。所有側係数の専用通信案は未実装。
- D は追加ghostなしで面共通の `R_f` から λとχ・ζをそろえて作り、凍結解析場と密度自己収束で最も有望。面ごとの勾配・closure再計算の費用は増える。短いXD pulseでのrank0 CPUはA/Dとも約2～3秒で差が小さいが、単発の全solver時間から計算費用の優劣を判定しない。実装はこの試験では一様Cartesianだけで検証した。
- D_normal_only は接線勾配を失い、係数誤差が解像度を上げても大きい。採用しない。

**暫定推奨:** 標準Aを維持し、Dを独立診断ブランチの有望候補とする。Dの凍結係数精度・分割非依存・密度自己収束は技術的な報告価値があるが、物理的な厳密解、AMR粗密境界のreflux後収支、非一様格子、十分な費用測定がないため、本番デフォルト変更や論文の一般的な精度優位主張はまだ支持しない。これらを終えた段階で採否を再判断する。WOR-224の別3f系列と混ぜず、既存の論文図への影響は、固定limiter回帰でA/D一致までを確認範囲とする。

## 再現資料

- 入力: `athinput.wor238_base`, `athinput.wor238_full3d`。凍結解析: `python3 frozen_analytic.py --output frozen_plm.csv`、図: `python3 plot_frozen.py frozen_plm.csv frozen_oblique_convergence.png`。
- 初回実コード: `WOR238_XORDER=3 bash run_frozen_actual.sh <absolute-output-dir>`（PPM・`NGHOST=4`）。ghost専用: `WOR238_XORDER=3 WOR238_LAYOUTS='split split8' WOR238_METHODS=A bash run_frozen_actual.sh <absolute-output-dir>`、続いて `python3 analyze_ghosts.py <output-dir> --output ghost_summary.csv`。PLMは`WOR238_XORDER=2`、`NGHOST=3`。
- 局所発展: `run_evolved_pulse.sh`, `analyze_evolved.py`, `analyze_oblique.py`。固定limiter回帰は `WOR238_METHODS='A D' WOR238_FIXED_LIMITER=true WOR238_FORCE_ONE_THIRD=true WOR238_END_TIME=0.0001 bash run_evolved_pulse.sh <output-dir>`。
- XD投入: `xd_evolved_highres.sbatch`, `xd_evolved_oblique.sbatch`, `xd_evolved_convergence.sbatch`。集計: `analyze_xd_highres.py`, `analyze_xd_oblique.py`, `analyze_xd_convergence.py`。XD raw HDF・実行ログは `/work/mizutaniks/wor238_face_20261228/evolved_highres/`, `evolved_oblique/`, `evolved_convergence/`、batchログは同ディレクトリの `highres_375726.out`, `oblique_375734.out`, `convergence_375741.out`, `convergence_375743.out`。要約CSVと図はこのブランチの `xd_results/`。局所rawログ/面CSVは `actual_frozen_*_runs/`, `actual_ghost_ppm_runs/`, `evolved_*_runs/` に保持し、Gitでは容量のため除外した。
