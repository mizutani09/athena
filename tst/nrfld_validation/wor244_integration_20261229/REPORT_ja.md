# WOR-244: 陽的FLD面閉包と輻射中間状態の統合比較

2026-12-29。WOR-238、239、242、243、245、247の結果を踏まえ、次期標準実装の候補をケース0〜3で比較した。ケース4（陰的な面σP/σRのC）は保留した。main、論文原稿、既存の掲載計算は変更していない。

## コードと比較の定義

基準は論文固定ソース commit 54494e9ee31c8abf87e2a7b9429748516383dd5d、src tree 62db17d416cd7f2e733b134d95f939a7c33746cf。独立worktreeから、次の2ブランチに分離した。

| 用途 | branch | commit | src tree |
|---|---|---|---|
| 本番統合候補 | codex/wor244-integrated-cases-20261229 | d3a2e584ac792a17e26d88896eea9d5399dba113 | fab9e9de33c509dfaea70b6134f6d89b51ff3f36 |
| 診断と再現資料 | codex/wor244-integrated-diagnostics-20261229 | fc88afbafa0f7fa8e7eabe22602c280003609a9d | 643b0bcd0a44e3286aa779d7f144a7008516d651 |

本番候補の最初のcommit 42891d7d0は、陽的面閉包Dと輻射star C1をopt-inで追加した5つのsource fileのみ。次のcommit d3a2e584aはDを伸長Cartesian格子で拒否する8行のガードである。診断ブランチは42891d7d0から分岐し、凍結R0、star fallback計数、試験PGen、解析scriptと結果だけを追加した。診断専用変更を本番候補へ取り込む必要はない。通常の物理試験では凍結R0を無効にしている。

| ケース | 陽的な面λ・ζ | 輻射中間状態 | 陰的σP/σR |
|---:|---|---|---|
| 0 | 現行A | 接触波による風上Er | 現行A |
| 1 | WOR-238 D | 風上Er | 現行A |
| 2 | 現行A | WOR-247 C1 | 現行A |
| 3 | WOR-238 D | WOR-247 C1 | 現行A |

Dは面Erと面σRの算術平均、面法線の2点差分、両側セルの中心接線勾配平均から一つのRを作り、同じRからλ、χ、ζを評価する。C1は接触波上流側の輻射状態に、外側波で得た密度比の1+λ乗を掛ける。これは固定係数の滑らかな圧縮関係に基づく近似であり、可変limiterの厳密Riemann解ではない。異常な密度比・非正値・非有限のstar値では既存の風上値に戻す。陽的な力・仕事、輻射移流、合成流束の控除は同一の面状態を使う。

新しい入力は fld/explicit_face_closure=A|D と fld/radiation_star_state=A|C1 で、両方の既定はA。CはC1の別名。陰的拡散係数、セル熱交換、mixed-frameの面σ比、時間積分、FGMRESのsource/defaultは変更していない。全物理対照はRK2、同一格子・初期値・時刻・dt・solver設定とした。FGMRES設定のログは restart=20、max_iterations=200、MG V-cycle前処理1回、線形目標1e-8。3D pulseではNewton目標を1e-10に明示した。

## 既往の独立精度検証

WOR-238の凍結解析場は今回再実行せず再利用した。斜め3:4の解析的Er場で、x方向ブロック境界の面λのL1誤差はRmax=3、N=192でA=4.56e-4、D=2.95e-4、Rmax=100、N=192でA=5.19e-3、D=8.65e-5。Dの96→192の次数はそれぞれ約2.00、2.05。純接線勾配では法線差分だけの閉包が誤ることも確認済みである。これは面係数の精度であり、今回の可変limiter時間発展の厳密解への誤差とは区別する。

WOR-242の固定λ=1/3、振幅0.5、t=0.1の非線形単純波を同じ独立セル平均解析解で再評価した。Dだけの変更では係数が一定なので、ケース0=1、ケース2=3の最終配列が全3解像度でbitwise一致した。

| Nx | 圧力L1 ケース0/1 | 圧力L1 ケース2/3 | Er L1 ケース0/1 | Er L1 ケース2/3 |
|---:|---:|---:|---:|---:|
| 64 | 1.368e-3 | 9.617e-4 | 2.188e-3 | 2.196e-3 |
| 128 | 4.995e-4 | 2.304e-4 | 8.323e-4 | 5.441e-4 |
| 256 | 6.296e-4 | 5.591e-5 | 1.412e-3 | 1.355e-4 |

ケース0のN128/256 Er誤差はWOR-242に記録された8.32e-4/1.41e-3を再現した。N256ではC1が圧力誤差を約91%、Er誤差を約90%減らした。質量・全エネルギーの相対収支は約1e-16。これは固定λの双曲試験であり、Dの可変λ効果を評価するものではない。

## 高波数の増幅

WOR-242/247の凍結係数・周期境界・移動背景の4×4 one-step Fourier行列を同じdiag binaryでケース0〜3に再適用した。N=128、u=-0.87、波数64（Nyquist）、固定dt=7.8125e-5、RK2、振幅1e-7。凍結R0は陽的な双曲閉包とsourceの診断設定であり、物理的な可変limiter＋拡散計算ではない。

| R0 | ケース0=1の最大固有値絶対値 | ケース2=3の最大固有値絶対値 |
|---:|---:|---:|
| 0 | 1.003484 | 0.994301 |
| 8.745 | 1.021215 | 0.999481 |
| 10 | 1.022203 | 0.999706 |
| 12 | 1.023436 | 0.999979 |

R0=10でケース0の増幅固有ベクトルを初期摂動にした400ステップ直接計算では、Nyquist成分のノルムはケース0/1で6519倍、ケース2/3で1.249倍。行列の予測はそれぞれ6528倍、1.249倍だった。C1側も初期から単調減衰はせず、非正規行列による過渡的増幅がある。今回のR0とdtでのspectral radiusが1未満という結果を、すべての可変limiter状態に対する無条件安定性とは解釈しない。D単独ではこの凍結閉包の増幅を変えず、改善はC1に由来する。

## 可変limiter、拡散有効の3D計算

斜め速度を持つ正値Gaussian輻射pulseを周期Cartesian領域[-32,32]^3に置き、σP=σR=0.005ρ系、可変limiter、物理的拡散・熱交換、輻射力・仕事・mixed-frame移流を有効にした。固定dt=0.00025、1ステップと20ステップ（t=0.005）を独立比較した。一様格子16³/32³/64³、中央[-16,16]^3を一段細分化した静的AMR（root32³、120 active leaf MeshBlocks）で、4ケースすべて完走した。N32の初期Rmaxはブロック内部勾配による概算で10.7、1ステップ後8.4であり、R=5〜20のセルはまだ多数残る。20ステップ後はRmax約0.05で、強い拡散によりケース差が急速に小さくなる。

N32の1ステップ後のErの体積重み付きL1ケース間差（code units）は以下。これは独立厳密解への誤差ではない。

| 格子 | 0→1 | 0→2 | 1→3 | 2→3 | 3−2−1+0 |
|---|---:|---:|---:|---:|---:|
| 一様 | 2.698e-9 | 2.157e-10 | 4.810e-11 | 2.554e-9 | 2.061e-10 |
| 静的AMR | 4.319e-9 | 1.835e-10 | 1.445e-11 | 4.269e-9 | 1.777e-10 |

このpulseではDの効果がC1より大きく、相互作用はD単独の差の数%程度。AMRの中心断面ではケース3−0の最大局所差は1.02e-6で、粗細界面近くとpulse中心に分布する。差の有無をそのまま精度の優劣とはしない。すべてのdouble HDF5物理runでrho、圧力、Erは正、star fallbackは0、例外的Newton/FGMRES受理は0。N64一様の相対質量・全エネルギー変化は各ケース最大約2e-16・2e-15。静的AMRは最大約2.5e-15・1.9e-12で、hydroとradiationのflux correction/refluxを含む。性能専用runのHDF5はsingle出力なので、そのHDF5から得る1e-8程度の見かけの保存誤差を物理solver誤差に数えない。

同じ初期場を有限B=(0.15,0.15,0.05)のHLLD/CTでも、一様16³/32³および同じ静的AMRで4ケースとも20ステップ実行した。全ケース正値、solver成功、fallback0。最も大きい静的AMRの全エネルギー相対収支は約1.9e-12、face Bから計算したdivBmaxは6.9e-16以下。非周期x1境界のHLLD shock tubeでもB=0/0.15、右側opacity倍率1/0.1の12条件が完走し、有限BのdivBmaxは1.23e-13以下、負の状態・fallbackなし。opacity倍率0.1ではDを変えた0→1のEr L1差は5.72e-6、C1の0→2差は3.35e-6。shockの独立厳密参照がないため、これも優劣の指標にはしない。

固定λの静的平衡では既定設定とケース0〜3が最終場まで同一で、rhoの最大変化は2.3e-16、速度は0。PPM、ghost3層の3D pulse1ステップはケース0/3とも完走し、最小圧力0.944、最小Er0.177、全エネルギー相対収支約1e-15。新入力を省略したdefaultとケース0を明示した同一PPM binaryの最終配列もbitwise一致した。

ケース3で同一の物理面をブロック内部・境界、同一rank・別rankへ移したN32比較では、最終primitiveの最大差は一様格子2.22e-16、AMRで7.77e-16。同一設定の再launchはbitwise一致した。これは解の分割依存性の検査であり、共有面流束の各stage直接照合についてはWOR-238の既存診断を参照する。

## 実時間とメモリ

全ケース同一の診断binary、同じrank配置・MeshBlock構成、同じ20ステップで順次実行した。uniform32³は4 rankで各5 launch、uniform64³は8 rankで各5 launch、静的AMR root32³は4 rankで各3 launch。以下は全実行wall中央値、括弧内は実測範囲。性能runのbinaryはdouble演算・single HDF5出力で統一した。RSSは/usr/bin/timeで測ったMPI launcher/childの最大process RSSであり、node合計メモリではない。別processの負荷による外れ値を含む。

| 格子 | ケース0 | ケース1 | ケース2 | ケース3 | FGMRES総反復 0/1/2/3 | RSS中央値の範囲 |
|---|---:|---:|---:|---:|---|---|
| 一様32³ | 2.053 (1.959–2.153)s | 1.846 (1.803–1.913)s | 2.127 (2.044–2.157)s | 1.828 (1.736–1.912)s | 541/439/541/435 | 98.2–98.4 MiB |
| 一様64³ | 27.568 (25.623–43.444)s | 21.133 (20.738–26.818)s | 27.089 (25.080–32.398)s | 21.830 (20.776–27.020)s | 1156/906/1150/893 | 266.2–266.6 MiB |
| 静的AMR | 10.682 (9.506–11.441)s | 10.203 (10.086–10.955)s | 10.658 (10.412–12.022)s | 10.652 (9.900–11.612)s | 857/850/859/852 | 192.7–192.9 MiB |

uniform64³のケース3はケース0よりwall中央値が約21%短いが、この入力ではFGMRES反復も約23%減る。pow演算やD面勾配の単体costが小さいと結論しない。AMRの時間範囲は重なり、明確な速度優位は見えない。どの比較もrestartとMG設定は共通であり、FGMRES既定幅20の変更は不要。

## 採用判断と制約

ケース3を**次期標準実装の第一候補**として推奨する。Dの根拠は面λ・ζの独立解析精度とブロック分割に依存しない定義、C1の根拠は固定λ非線形単純波の誤差減少と今回の高波数増幅抑制である。同じ実装を組み合わせた3D可変limiter、静的AMR/reflux、有限B HLLD/CT、急峻opacity・非周期境界、PPMでも新しい破綻は見られなかった。これらの結果だけで任意のshockや長期薄領域の精度優位を主張しない。

適用範囲は均一Cartesian格子で、AMRでは各levelが均一な今回の形。Dには非Cartesian guardと伸長Cartesian guardを設けた。現行Newton driverも伸長格子を先に拒否するため、この構成では後者のguard自体は発火せず、将来の経路変更に対する防御となる。独立した動的regrid、長時間強shock、非Cartesian、表opacity/EoS、薄い拡散支配の全条件は今回の統合試験対象外である。WOR-245の既知の薄い条件ではFGMRES(20)が停滞し、幅50/上限500で救済した事例がある。ケース3がそのsolver制限を解消したと仮定しない。linear未収束とNewton backtracking停止も区別する。

現行論文掲載計算は固定版54494e9eで実行された事実を維持し、source SHAを置換しない。次期候補3を正式採用する場合、掲載計算との一致が必要な代表verification/applicationを新sourceで再評価する判断が別途必要。今回の小規模差を理由に全掲載計算を直ちに再走させる根拠はない。ケース4と陰的σ比はWOR-243の判断どおり保留し、FGMRES defaultも維持する。

## 再現資料

このディレクトリに入力、全runのcommand_manifest.csv.gz（249 runの正確なCLI、input hash、binary hash）、主要CSV、PDF/PNG、再生成Python、double HDF5から抽出したselected_fields.npz/json、代表runのsample_logs/*.log.gzを置いた。全raw HDF5と全ログはローカルのraw/に保存し、Gitへは約13 MiBの選択場のみ入れた。主要なdiag binaryはdouble HDF5 pulse 26df5652…、HLLD pulse f4b1052c…、HLLD shock 5a126d3b…、固定λ単純波419c986c…、再測定Fourier/静的平衡63be7dc2…、性能d9fdfaac…、PPM ae1c1240…。完全SHAは各CSV。production-only HLLC smokeは114891ec…、HLLD smokeは56c45e6b…。

| 図・資料 | PDF | PNG | 元データ |
|---|---|---|---|
| 固定λ単純波の解析誤差 | [PDF](simple_wave_exact_errors.pdf) | [PNG](simple_wave_exact_errors.png) | [CSV](simple_wave_errors.csv) |
| 高波数1段増幅率 | [PDF](fourier_high_k_spectral_radius.pdf) | [PNG](fourier_high_k_spectral_radius.png) | [CSV](fourier_spectral_radius.csv) |
| 高波数400ステップ | [PDF](fourier_long_validation.pdf) | [PNG](fourier_long_validation.png) | [CSV](fourier_long_validation.csv) |
| 可変limiter pulseの2因子差 | [PDF](pulse_factorial_early.pdf) | [PNG](pulse_factorial_early.png) | [CSV](pulse_comparison.csv) |
| 静的AMR中心断面 | [PDF](amr_slice_case0_vs3.pdf) | [PNG](amr_slice_case0_vs3.png) | [NPZ](selected_fields.npz) |
| HLLD shock、opacity段差 | [PDF](hlld_opacity_jump_profiles.pdf) | [PNG](hlld_opacity_jump_profiles.png) | [CSV](shock_comparison.csv) |
| 全実行wall | [PDF](pulse_wall_time.pdf) | [PNG](pulse_wall_time.png) | [CSV](performance_summary.csv) |

代表的な再生成手順（診断ブランチのrootで実行）:

1. python3 configure.py --prob=nrfld_advect_radiation_pulse --eos=adiabatic -nrmgfld -hdf5 -h5double -mpi
2. make -j12
3. python3 tst/nrfld_validation/wor244_integration_20261229/run_pulse_cases.py --n 32 --amr --ranks 4 --rep 1 --tlim .00025
4. python3 tst/nrfld_validation/wor244_integration_20261229/analyze_pulse.py
5. python3 tst/nrfld_validation/wor244_integration_20261229/make_figures.py

厳密単純波はrun_simple_wave.pyとanalyze_simple_wave.py、高波数はrun_fixed.py・fourier_amplification.py・validate_fourier_long.py、HLLD非周期shockはrun_mhd_cases.pyとanalyze_shock.py。各runのinput.inとcommand.jsonはraw/にあり、Git上では入力template、script、command manifestから復元できる。性能の比較は-h5doubleを付けない同一binaryで行い、科学的保存性は-h5doubleのrunだけで評価する。
