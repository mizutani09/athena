# Reduced stability screens

## 2026-12-07: common solver / pressure-floor correction

最新の検証は [エネルギー・人工大気監査](energy_atmosphere_review_20261207.md)。
共通ソルバ統合、保存的粗細面演算子、低圧力floorの別branchへ移行した。
旧長期runには粗細面非保存と人工的なfloor加熱があるため、安定性の認定は保留。
長期比較357796/357798/357799/357810を参照。

### 重要な運用上の訂正：旧P-large-aジョブ

2026-12-07 12:52 JSTに355864を再確認したところ、Slurm上のRUNNING表示に
反して、cycle=8449、t=2117.6004（約4.5 t_dyn）から進んでいなかった。
stdout最終更新は12月6日19:47 JSTで、約17時間無更新。計算ステップの平均CPU
時間は約20時間48分であり、待ち行列中だったわけではない。MPI/タスク進行や
ソルバー内の停止を疑うが、スタックを取得しておらず原因は未確定。
以前の「継続中」という記載はスケジューラ状態のみの確認で、不十分だった。
最新の .00043.rst（12月6日19:44、約4.27 GB）と全ログを保持したまま355864を
停止し、それに依存する旧回転ジョブ355865も取消した。これらを安定性の証拠に
含めない。新しいモデルの短時間検証357703--357705とは独立の問題である。

## 共同検討用の整理：2026-12-07、短時間対照試験の終了後

現時点で、CE初期条件として十分に検証された定常対流星はできていない。
判断基準は速度ゼロではなく、対流があっても質量・平均半径・熱収支・運動
エネルギーの統計量が長期に漂わないことである。以下の半径は恒星トレーサー
質量で重み付けした平均半径であり、光球半径ではない。

### 観測事実と、まだ確定していない原因

1. **従来の外層処理では熱が蓄積する。** 回転あり・なしとも20--30 t_dynでも
   平均半径が増加する。実測の境界放射流出は中心加熱の時間平均3--6%。
   初期1D分布ではPlanck熱交換抑制が光学的厚さ約20万、外側に約0.29 M_sun
   のガスがある深さに及ぶ。人工大気だけを切り離したつもりの処理が恒星外層
   にも及ぶ点は重要。ただし、これを変更すれば全問題が解決するわけではない。
2. **熱交換を外縁まで残すと、強い放射流出と収縮に変わる。** 10--20 t_dynの
   放射流出は投入エネルギーの約3.3倍、平均半径は同区間で約6--8%減少。
   初期モデルは力学的平衡を意識して構築したが、各半径で放射と対流が同じ
   光度を運ぶ熱的平衡は保証していない。初期の熱的再調整と、外層処理の
   人工的影響を区別する必要がある。
3. **大きな運動を持つモデルには未説明のエネルギー収支残差がある。** 中心加熱と
   境界放射流出を補正しても10 t_dynで約0.02 |W|残る。ガス・輻射の移流境界
   輸送と重力の境界項をまだ全て測っておらず、これをそのまま数値誤差とは
   呼べない。温度/内部エネルギーの下限補正、輻射正値補正、mixed-frame項の
   離散化や項の分割も確認対象。
4. **一部の冷たく希薄なセルで非線形解法が難しくなる。** 0.2勾配モデルでは
   約6.55 t_dyn、rho~1.43e-12 g/cm3、T~1743 KのセルでNRが失敗。
   dtは増大しておらず、FGMRESの線形反復は収束していた。熱交換源項はほぼ
   ゼロなのにmixed-frame源項が古いガス内部エネルギーより大きい。
   物理的な急変、人工的な熱交換遮断、非線形係数更新、数値的な正値制約の
   どれが決定的かはまだ未確定。

### 直近の対照試験で分かったこと

- 357637：通常設定を56ランクで再開すると元の失敗時刻を通過し、t=3080まで
  完了（10分37秒）。元の失敗計算は112ランクだった。丸め、分割、再開時の
  dt/状態再構築への感度を含むため、「必ず同じセルで再現する」とは言えない。
- 357638：バックトラック上限を4→12にすると15分で時間切れ。元の失敗時刻は
  通過したが、通常設定の56ランク試験も通過しており、改善の証明にはならない。
- 357639：mixed-frame源項を外すと同区間を2分24秒で通過。収支残差は
  1.13e-3→2.93e-6 |W|に減少。ただし区間は約0.0095 t_dynに過ぎず、物理を
  変更した対照試験である。放射力・輻射移流はONのまま、explicit/implicitの
  mixed-frame仕事源項がOFF（起動ログで確認）。恒星モデルとして採用しない。
- 357641/357642：同じ20 t_dynチェックポイントから約0.1 t_dyn、CFL=0.3/0.15。
  収支残差は2.418e-4/2.409e-4 |W|で、刻みを半減してもほぼ変わらない。
  最初の履歴出力時刻による区間長差は約0.6%。単純な時間刻み不足だけが原因
  という説明は弱くなったが、時間積分以外の誤差や未計上の輸送は除外できない。

### 試した方法の見取り図

| 変更 | 結果・現時点の解釈 |
|---|---|
| 中心の近似を強め、root16/32の小規模モデルへ | 複数t_dynを反復検証可能になった。外層問題は残る |
| root16→32、表面L1→L2 | 粗い格子の過渡運動は減少。ただしL1/L2の長期膨張は近い |
| 箱の半幅1200→1800 R_sun | 境界での恒星トレーサー損失は減るが、膨張は残る |
| 回転なし/あり（q=0.25の同期自転） | 両方で長期ドリフト。回転だけの問題ではない |
| 中心加熱なし/半分/標準 | 加熱なしが比較的静か、半分では膨張も減少。全てFLDはON |
| 初期速度減衰を5 t_dynで解除 | 対流の発達を遅らせるが、膨張は解消しない |
| 人工大気密度・圧力を10分の1 | 従来の深い熱交換遮断のままでは膨張改善なし |
| 熱交換領域を外縁まで拡張 | 熱収支が大きく変わり、収縮へ。まだ定常でない |
| 外層再構築、温度勾配の追加0/0.2/0.5 | 冷え方と運動が変化。強い勾配でNR失敗/計算コスト増大 |
| 再構築後の外縁へ熱交換領域を合わせる | 人工大気を急冷していた最初のステップの失敗を解消 |
| FGMRES(40)/400、再開時の負荷分散修正 | 過去の線形停滞・MPI再開エラーを改善。恒星の熱平衡とは別問題 |
| CFL半減、NR探索回数増加、mixed-frame源項OFF | 上述の短時間対照。源項/エネルギー処理を重点調査中 |
| EoS/opacity tableを滑らかにする | まだ行っていない。今回の失敗が表の不連続に同期する証拠は未取得 |

議論したい点は、(a)外層の熱交換抑制を固定半径で置く近似の妥当性と、流体に
追随する区別への変更、(b)光球・人工大気の温度と光度をどう整合させるか、
(c)質量・半径・外層エントロピーのどれを固定して熱的緩和を許すか、である。
数t_dynの力学的安定だけでは、熱的な初期再調整の完了は保証されない。

追加ジョブ357703は元と同じ112ランク・同じチェックポイントの再計算。
これは4分47秒でt=3080まで正常終了した。56/112ランクの双方で再開後は
元の失敗時刻を通過したため、ランク数だけを原因とはできない。再開による
ブロック再配置、反復状態や時間刻みの再構築、丸めへの感度などが未切り分け。
357704は20 t_dynモデルでもmixed-frame源項OFFの影響を比較する。
357705は明示的な輻射仕事更新が負の輻射エネルギーを生成した場合にセル情報を
出して停止する診断をONにする。後二者は同じ約0.1 t_dyn区間で比較する。
長時間の安定性判定ではなく原因切り分けであり、40 t_dyn延長は未投入。

## Later progress review, 2026-12-07

Final and interrupted-run summaries are in `results/20261207/latest`.
All previously submitted reduced-model jobs have now terminated; numerical
completion is not a stationary-star acceptance. Old production 355864
continues independently on P-large-a.

| job | outcome | endpoint t_dyn | interval mean-radius change | radial Mach RMS |
|---|---|---:|---:|---:|
| 357125 nonrotating L2 | completed, 3h17m40s | 20 | +3.86% (10--20) | 0.109 |
| 357131 thinner atmosphere | completed, 1h04m22s | 10 | +7.25% (0--10) | 0.165 |
| 357310 extended coupling | completed, 2h26m29s | 20 | -7.64% (10--20) | 0.329 |
| 357311 reconstructed surface | completed, 2h29m57s | 20 | -5.87% (10--20) | 0.357 |
| 357315 gradient addition 0.2 | NR failure, 3h16m49s | 6.548 | +4.80% | 0.427 |
| 357316 gradient addition 0.5 | wall-time limit, 4h00m09s | 6.332 | +4.97% | 0.416 |
| 357317 gradient addition zero | completed, 2h13m55s | 10 | -5.99% | 0.495 |

Thinning the artificial atmosphere alone did not fix the old model's
expansion. The extended-coupling models radiate 3.315/3.313 times the injected
energy during 10--20 t_dyn and still contract at about 0.65% per t_dyn over
the last five dynamical times. Their radiative-boundary/source-adjusted
energy residuals are +0.0221/+0.0215 |W|, much larger than the previous low-
amplitude cases. Boundary gas/radiation advection and gravitational fluxes
are not included in this residual. EOS energy/temperature floors and explicit
radiation positivity clamps are also possible contributors. Do not label
these runs thermally stationary or assume the residual is all numerical error.

The 0.2 failure occurred at cycle 14887, t=3077.90635, dt=0.0308761 (no dt
doubling). NR backtracking was exhausted after three iterations; the gas
maximum residual was 0.932 although the total-energy maximum was 0.0146.
The failing cell had coordinates (-1068.75,-206.25,93.75) R_sun, density
1.43e-12 g/cm3 and temperature 1743 K. Reported dt*thermal-source was about
-9.1e-22 code units while dt*mixed-source was 2.04e-4, compared with old gas
energy 3.38e-6. This identifies a mixed-frame-dominated cold, dilute cell;
it does not yet establish whether the discretization, opacity feedback,
line search, or artificial thermal decoupling is responsible. FGMRES itself
was converging. The 0.5 run was still solving NR successfully when the
four-hour wall limit was reached; its dt had fallen to about 0.0099.

Short M-debug tests, all in independent directories with unchanged restarts:

- 357636 reloads extended-coupling t=20 t_dyn and advances to t=9404; passed.
  A 40-t_dyn extension was prepared but NOT submitted because the energy
  residual warrants investigation first.
- 357637 reproduces the 0.2 failure from checkpoint .00074 (cycle 14800),
  targeting t=3080 with the original CFL 0.3 and mixed-frame physics.
- 357638 changes only line-search settings to 12 backtracks / minimum scale
  1e-6, retaining CFL 0.3 and mixed-frame terms.
- 357639 disables the mixed-frame source as a diagnostic control only.
  It is not a candidate physical production model.
- 357641/357642 evolve the same extended-coupling 20-t_dyn checkpoint for
  another 0.1 t_dyn at CFL 0.3/0.15. Their purpose is to test timestep
  sensitivity of the energy residual, not to accept stellar stability or
  replace CFL 0.3 with a fixed timestep.

No further blind extension of the strongly superadiabatic cases is submitted.
All new probes have 15-minute limits; follow-up decisions require their
actual residuals, failed-cell diagnostics, and integrated energy budgets.

## Review on 2026-12-07: thermal balance and surface initialization

Five runs completed; L2 continuation 357125 was still running at 19.066
t_dyn when sampled. L3 357129 and thin-atmosphere 357131 were still queued.
JSONs under `results/20261207` use five-t_dyn late windows; the partial L2
snapshot is explicitly named as partial. Radius refers to tracer-mass-
weighted mean radius, not the photospheric radius.

| job | interval t_dyn | final radial Mach RMS | radius change over segment | late radius slope per t_dyn |
|---|---|---:|---:|---:|
| 357124 nonrotating L1 | 10--20 | 0.0974 | +3.78% | +0.753% |
| 357125 nonrotating L2, partial | 10--19.066 | 0.1076 | +4.44% | +0.933% |
| 357126 rotating L1 | 20--30 | 0.1117 | +6.04% | +0.541% |
| 357127 larger box | 10--20 | 0.1173 | +3.85% | +0.668% |
| 357128 extended thermal coupling | 0--10 | 0.3678 | -2.49% | -1.324% |
| 357130 reconstructed surface, extended coupling | 0--10 | 0.3923 | -4.28% | -1.279% |

Trapezoidal time averages of the recorded physical-boundary radiation flux,
divided by input luminosity, are 4.97%, 4.19% (partial), 3.27%, and 5.82% for
the first four rows. Thus low outgoing luminosity persists over many dynamical
times. These configurations are mechanically bounded but not thermally
stationary; no further identical baseline extension is submitted now.

Extending Planck coupling reverses expansion into contraction. Global energy
minus injected luminosity changes by -0.0482 |W| (357128) and -0.0472 |W|
(357130). These are not automatically numerical conservation errors: the
old binaries did not record outgoing radiation flux. New diagnostic restart
357305 measures L_out=1.662e39 erg/s at t=4703, about 3.73 times L_in. The
next interval must test whether cooling decays toward balance as the initial
thermal structure adjusts. Contraction and increased Mach alone do not
justify stopping these models.

The C++ `audit_surface_exchange_depth.cpp` integrates the original spherical
profile's opacity-density product from a specified radius to its endpoint.
It omits exterior atmosphere, so its optical depth is a lower bound for that
initial profile, not an evolved Cartesian radiation diagnostic. At the start
and end of the original Planck taper it obtains tau=425446 and 196720, with
0.4493 and 0.2916 M_sun of profile gas remaining outside. This means the old
thermal decoupling reaches substantial optically thick envelope material,
not just negligible artificial atmosphere. Results and integration inputs
are in `results/20261207/initial_exchange_depth.csv`. An analytic fixture
with constant extinction and constant r^2 rho verifies the partial-interval
integration (cut 1.5, tau 4.5, mass 6 pi in fixture units).

### Additional tests and a localized initialization failure

- 357305 / 357306: debug restart checks for extended coupling and rebuilt
  surface completed (28 / 46 seconds). Long continuations 357310 / 357311
  target 20 t_dyn on 2 nodes, M-bulk-a, six-hour limits, recording transport.
- 357307 / 357308: surface reconstruction with superadiabatic gradient-cap
  additions 0.2 / 0.5 failed on the first CFL step in debug; no long run was
  submitted for these inputs. Their reconstructed edges were 7.59089e13 and
  7.40076e13 cm, while the Planck taper still started at 7.82134e13 cm.
  The 0.2 case's failing cell lay at r approximately 1106 R_sun, outside its
  rebuilt star: rho=1.70193e-11 g/cm3, T_gas=10785 K, radiation energy about
  2.6e4 times below its local LTE value. Full thermal coupling had inadvertently
  included hot artificial atmosphere. NR backtracking failed at iteration 0;
  this is a surface-initialization mismatch, not a timestep-growth failure.
- Corrected inputs end the 3e12 cm Planck taper at each measured rebuilt edge.
  This leaves a thin explicitly approximate surface transition; it is not a
  claim of a resolved photosphere. The 0.2 corrected case (357312) passed ten
  CFL=0.3 steps in 42 seconds; long job 357315 targets 10 t_dyn on 2 nodes.
  Matching 0.5 and zero-addition controls are checked separately (357313,
  357314). The zero-addition control is essential to distinguish the gradient
  change from alignment of the thermal-coupling region.

These profile experiments use the unchanged diagnostic binary
52bf95578b592e596b635e102e2ea7e292b2f9b544cc44e5be9963283cba039d,
FGMRES(40)/400 and unrestricted CFL-selected steps at CFL 0.3. No density,
opacity or EOS table smoothing is imposed. The gradient cap is an approximate
preparation prescription, not a self-consistent mixing-length flux solution;
adoption requires several undamped dynamical times and measured thermal and
structural stationarity.

Corrected 0.5 and zero-addition starts (357313/357314) also passed ten CFL
steps, in 38/49 seconds. Their 10-t_dyn long jobs are 357316/357317,
respectively, each 2 nodes with a 4-hour limit. Thus the new follow-ups are
357310, 357311, and 357315--357317. At final review 357315/357316 were
running; the other three were queued. Existing L2 job 357125 was still running.

The analyzer now integrates the measured boundary radiation luminosity by
the trapezoidal rule. Adding this known sink to the source-adjusted energy
change gives residuals +2.70e-4 |W| (357124), -1.40e-5 |W| (357126), and
+3.19e-4 |W| (357127). Advected gas/radiation energy and gravitational boundary
fluxes remain unaccounted for, so this is not a complete numerical energy
error. Nevertheless the retained heating is much larger than these residuals,
supporting a thermal-transport interpretation rather than unexplained energy
creation. The emitted/injected ratios agree with an independent integration;
legacy histories without flux diagnostics reproduce their previous JSON.

Priority decision: cancel pending old-model L3 job 357129, which retains the
deep Planck cutoff. L1/L2 already show similar long-term trends and the
measured heat-retention mechanism is not removed by refining that model.
Spend the high-resolution budget on promising corrected surface treatments
after their multi-t_dyn screening. Keep thin-atmosphere 357131 as a distinct
control of external transport. No running production job was canceled.

## Completed-control review, 2026-12-06 evening

All six previously queued reduced-model jobs completed successfully. This
does not establish stationary stellar structure. Numerical summaries are
preserved in `results/20261206/wor182_JOB.json`; continuation drifts use the
first sample of that segment as their reference.

| job | interval (t_dyn) | wall time | final radial Mach RMS | mean radius change in interval |
|---|---|---|---:|---:|
| 356832 nonrotating L1 | 3--10 | 44m05s | 0.1678 | +5.40% |
| 356833 rotating L1 | 10--20 | 57m42s | 0.0920 | +6.01% |
| 356840 nonrotating box1800 | 0--10 | 56m53s | 0.1876 | +8.71% |
| 356842 nonrotating L2 | 0--10 | 3h13m02s | 0.1704 | +7.22% |
| 356843 half core heating | 0--10 | 1h02m56s | 0.1167 | +4.07% |
| 356844 temporary damping | 0--10 | 1h03m01s | 0.1693 | +8.37% |

The nonrotating L1 full-chain radius change is approximately +7.40%, close
to L2. During 8--10 t_dyn their mean Mach numbers are 0.1837 and 0.1875;
mean perturbation kinetic energies are 0.00448 and 0.00461 |W|. Both radii
decrease over that interval (-0.94%, -1.24%). This argues against surface L1
resolution as the sole driver of the slow evolution, but is not a full
resolution-convergence claim. The larger-box control loses only 4.5e-7 of
stellar tracer mass, versus roughly 8.4e-4 for L1/small-box continuation and
9.6e-4 for L2. The proximity of the small-box boundary deserves attention.

Rotating expansion persists across all five two-t_dyn windows from 10 to 20:
radius grows 1.34%, 1.06%, 1.33%, 0.99%, and 1.15%, respectively. Its mean
perturbation kinetic energy also grows from 0.00289 to 0.00481 |W| between
the first and last window. This is secular evolution, not a claim of a
stationary convective state based on a quiet final single-window slope.

The analyzer now accepts an optional final `LATE_WINDOW_TDYN` argument;
the default remains 1 and reproduces the original JSON exactly. Five-t_dyn
fits are saved separately as `wor182_JOB_5td.json`. Radius slopes over these
longer windows are +0.720%, +0.529%, +0.854%, +0.712%, +0.337%, and +1.283%
per t_dyn for jobs 356832, 356833, 356840, 356842, 356843, and 356844.
The fits are sample-weighted, as in the original analyzer; the independent
two-t_dyn interval comparisons above guard against overinterpreting one fit.

Temporary damping delays convective development but does not cure expansion.
Half heating approximately halves the radius response. Source-adjusted global
energy changes are small compared with injected energy (e.g. -4.68e-4 |W|
versus +0.0200 |W| injected in L2); this motivates measuring outgoing fluxes.
That residual includes boundary transport and numerical effects and must not
be labeled an exact radiative luminosity measurement.

### Thermal-transport diagnosis

Code inspection confirms physical Marshak radiation boundaries on all six
faces with external radiation temperature 100 K. Radiation ghost copying is
not itself evidence of a zero-flux physical boundary: NRFLD applies its
explicit Marshak face term separately.

However, the current Planck opacity multiplier starts decreasing at
5.64164e13 cm (811 R_sun) and reaches zero 3e12 cm farther out (854 R_sun),
inside the profile's 1124 R_sun outer radius. Rosseland transport remains
enabled there. Gas beyond the taper cannot efficiently exchange heat with
radiation; this is a candidate bottleneck for convectively transported heat,
not yet a proven cause. The unmodified initial-profile audit estimates
L_diff/L around 0.014 at 800--900 R_sun and 0.030 at 900--1000 R_sun. Its
dimensional convective speed estimate becomes transonic outside 900 R_sun,
so a physically adjusted radiative surface may be needed rather than merely
a smaller numerical timestep.

New independent startup controls: surface L3; tenfold lower artificial
atmosphere density/pressure (same P/rho); Planck taper moved to the outer
profile radius; and the latter combined with the existing radiative-surface
reconstruction anchored at rho=1e-9 g/cm3. Each must pass its own debug
test before a long submission. The reconstructed model changes the initial
surface and must be assessed for mass/radius changes as well as dynamics.

The separate `exp/wor182-thermal-budget-20261206` branch adds ten read-only
history diagnostics: physical-boundary radiative luminosity and radiative,
gas-enthalpy, and mass fluxes in shells centered at 400, 800, and 1100 R_sun
(100 R_sun width). Boundary flux uses NRFLD's Marshak law. Shell fluxes are
finite-width averages, not exactly conservative AMR surface integrals.
Gas enthalpy includes bulk motion; it is not the convective correlation flux.
Radiation advection, kinetic and gravitational energy transport are not
included in those shell columns. Positive flux is outward. No solver or
source equation is changed, and restart storage layout is unchanged.

Build 357098 completed on M-debug in 1m29s, binary SHA-256
`52bf95578b592e596b635e102e2ea7e292b2f9b544cc44e5be9963283cba039d`;
source scf_rsg.cpp SHA-256
`ce1ff0d0b31381fe786e8323f3d05825d84ead6849e3a2bd3b2845707478b984`.
An old/new binary continuation comparison is required before using it for
long transport-budget runs. Existing production job 355864 continues
independently on P-large-a; the collapse dependency chain is outside this
task and has not been modified.

Diagnostic regression: new-binary job 357116 and old-binary job 357119
restarted the same nonrotating L1 checkpoint, on 56 ranks, to code time 4703.
Every value in the original 100 history columns matched at the written
12-digit precision. The extended history also passed the C++ schema/finite
value checks. L2 and rotating restart checks 357117 and 357118 completed.
Their final outgoing boundary radiative luminosities were 2.77e37 (L1),
2.58e37 (L2), and 1.28e37 erg/s (rotation), respectively: approximately 6.2%,
5.8%, and 2.9% of the injected luminosity. These are snapshot measurements,
not time-averaged thermal equilibrium or numerical energy-error estimates.

Transport continuations: 357124 (nonrotating L1, 10--20 t_dyn), 357125
(nonrotating L2, 10--20), and 357126 (rotating, 20--30), each 2 nodes /112
ranks, M-bulk-a, 6-hour limit. History spacing is five cycles. Existing
run directories, checkpoints, and binaries are untouched.

Additional transport continuation 357127 uses the nonrotating +/-1800 R_sun
domain (10--20 t_dyn), after preflight 357120. Surface L3 preflight 357099
completed ten steps in 9m01s with 2808 blocks. M-bulk-a permits at most three
nodes per job, so the initially proposed eight-node submission was rejected
without creating a job. The accepted L3 job 357129 uses 3 nodes/168 ranks,
a 12-hour limit, and initially targets 3 t_dyn; it is a convergence screen,
not a final stationary-star acceptance run. Actual parallel cost will decide
extensions. Outer-coupling preflight 357121 passed and long job 357128 targets
10 t_dyn on 2 nodes (4-hour limit).

Radiative reconstruction preflight 357122 passed in 50 seconds. The rebuilt
outer radius is 7.90804e13 cm, endpoint temperature 8296 K, and the anchor's
radiative fraction is only 0.0215. The routine selected its convective branch
throughout (31568 convective substeps, zero radiative substeps). Thus this is
not a demonstrated radiative-equilibrium surface, despite the option name;
it is an EOS-consistent convectively limited surface reconstruction. The
initial profile remains an approximation that must be evaluated dynamically.
Its 10-t_dyn run is 357130 (2 nodes, M-bulk-a, 4-hour limit). The thin-
atmosphere replacement preflight 357123 completed in 21 seconds; its
10-t_dyn run is 357131 with the same resources. Thus jobs 357124--357131
are the eight new long tests. All were pending for priority at final review.
The light speed is the physical c converted to code units; the present FLD
implementation rejects the removed reduced_c_factor parameter. A reduced
light-speed approximation is therefore not the explanation for low escape
luminosity in these runs.

Queue migration note: in-place partition changes triggered XD's submission
plugin and reset the allocated task count of the first atmosphere smoke to
one. That startup was stopped (357100); its results are not used. Replacement
357123 requests 56 ranks explicitly. Other pending short checks were likewise
replaced with explicit M-test-a submissions, and their predecessors canceled.
No production run or checkpoint was canceled or overwritten.

## Controlled follow-ups submitted on 2026-12-06

All four new runs start from the same nonrotating m8.0066/r129 profile,
retain material-table EOS, mixed-frame FLD, CFL 0.3 and FGMRES(40)/400,
and target 10 t_dyn. The reference is luminous root32, box +/-1200 R_sun,
surface L1 (356612, extended by 356832). Launch recipe:
`analysis/wor182/xd_reduced_controls_20261206.sh`.

| isolated change | M-debug preflight (completed) | M-bulk-a long run | purpose |
|---|---:|---:|---|
| box +/-1800 R_sun | 356837 | 356840 | match rotating root-grid spacing/domain |
| surface L2 | 356838 | 356842 | resolve surface transport and force gradients |
| core heating 0.5 L | 356839 | 356843 | test sensitivity of expansion to thermal driving |
| temporary velocity relaxation | 356841 | 356844 | distinguish mapping transients from persistent evolution |

Long jobs request 2 nodes / 112 ranks and a 4-hour limit each, not a
4-hour runtime prediction. Preflights completed ten CFL-selected steps:
matched box 25 s, L2 46 s, half heating 21 s, relaxation 21 s. L2 grew to
568 blocks versus 176 for L1. These short checks establish startup health,
not stellar stability. Histories and actual runtimes will decide subsequent
extensions. All results are still pending at submission.

Relaxation uses tau=0.1 t_dyn until 2 t_dyn and a linear decline of its
coefficient to zero at 5 t_dyn, with no permanent core drag. This is inspired
by, but is not the exponential-timescale prescription of Ohlmann et al.
Only the final five undamped dynamical times are admissible for its stability
comparison. Half heating is a diagnostic, not a replacement stellar luminosity.

### Profile and literature audit

The existing C++ stratification audit was rerun on the exact nonrotating
profile (SHA-256 7cc6a7ebfbb474eea5fe347179ea5f4c6e4f26f681675886414e9e8df2dbaafc).
Its CSV now also records H_P=P/(rho g_eff), where g_eff is inferred from the
profile pressure derivative, not from the discrete 3D gravity solve.
Minimum H_P is 38.69 R_sun below 129 R_sun, 54.83 between 129 and 400,
78.92 between 400 and 800, and 34.54 beyond 800. Nominal surface cell widths
are 37.5 (L1), 18.75 (L2), and 9.375 R_sun (L3) on the +/-1200 root32 mesh.
Thus the outer minimum spans only 0.92, 1.84, or 3.68 cells respectively.
These are profile/nominal-level estimates; actual AMR coverage must also be
checked. The core has its independent L3 hierarchy.

The transport audit, using L=4.4525757144e38 erg/s and the actual heating
radius 8.9658989327023711e12 cm, estimates mean L_diff/L of 0.212 at
100--200 R_sun, 0.152 at 200--400, and 0.061 at 400--800. The corresponding
dimensional convective Mach scales are 0.099, 0.132, and 0.311. These are
initial-profile diffusion estimates and the order-of-magnitude scaling
(L_conv/(4 pi r^2 rho))^(1/3), not measured fluxes or saturated velocities.
They imply substantial convective transport is required. They do not alone
prove why the simulated radius increases.

Relevant methods and their application here:

- [Ohlmann et al. 2017](https://arxiv.org/html/1612.00008v1): core replacement,
  EOS-consistent reconstruction, pressure-scale-height resolution, and a
  damping-free validation interval. Their numerical cell-count criterion is
  scheme-specific and cannot be used as a convergence guarantee for 4wz+FLD.
  Their convective models also illustrate why growing noncoherent motion
  alone does not establish failure. This motivates the L2 and relaxation controls.
- [Lau et al. 2025, section 2.5](https://arxiv.org/html/2503.20506v2): mechanical
  equilibrium does not imply thermal equilibrium; nonuniform radiative
  luminosity can produce delayed entropy redistribution and convection.
  Their default photospheric/nuclear treatment differs from ours. This
  motivates the luminosity control and a radial flux/entropy budget, rather
  than assuming that several quiet dynamical times establish thermal balance.
- [Freytag et al. 2017](https://doi.org/10.1051/0004-6361/201629594): global
  radiation-hydrodynamic convective models with softened cores; localized
  core drag and gradual luminosity changes are possible numerical preparation
  strategies. Permanent drag is not adopted here because it would require
  measuring its effect on envelope transport and the intended CE initial state.
- [Kaeppeli & Mishra 2016](https://doi.org/10.1051/0004-6361/201527815) and
  [Kaeppeli 2022 review](https://pmc.ncbi.nlm.nih.gov/articles/PMC9581881/):
  well-balanced gravity/pressure discretization targets spurious flow at its
  numerical source. This remains a separate implementation option if force
  residuals persist under refinement; it is not interchangeable with initial
  hydrostatic reconstruction or physical thermal equilibrium.

Decision after these runs: compare several late-time windows of radius,
mass, energy, angular momentum and radial/nonradial kinetic energies. If L2
materially changes the result, perform L3 and measure actual H_P/dx coverage.
If heating sensitivity dominates, measure radial radiative plus enthalpy
fluxes and entropy accumulation before adjusting the envelope entropy or
photospheric matching. Existing taper diffusion/exchange histories are local
volume diagnostics, not the escaping stellar luminosity; do not infer global
thermal balance from them alone. No opacity smoothing is justified solely
by a physical opacity bump. A knot-correlated numerical defect would need
to be demonstrated first.

## Status reassessment on 2026-12-06

Later histories supersede the provisional stationarity statements below.
Job 356614 (rotating, luminous, root32) reached 10 dynamical times, but its
mean radius grew another 2.0% between 6 and 10 dynamical times. The final
one-dynamical-time radius slope is +0.00665/t_dyn and total kinetic-energy
slope +0.0763/t_dyn. This establishes numerical survival and bounded motion
over the tested interval, not full thermal or statistical stationarity.
Continue to 20 dynamical times to test persistent expansion.
Submitted job 356833 (2 nodes, M-bulk-a, 2-hour limit), after completed
M-debug restart test 356831. Nonrotating extension job 356832 targets
10 dynamical times with the same resources, after M-debug test 356830.
Both retain CFL 0.3, FGMRES restart 40 / maximum 400 iterations, no damping,
and the pinned binary 6615c99853f5fb45c22dc87f795ecd47a54150d50daf435f97c4dec2a9a983b0.

Job 356616 (nonrotating, no core heating, root32) reached 10 dynamical times
with radial Mach RMS 0.0350 and final radius slope +0.00115/t_dyn. This is a
promising nearly stationary control. Job 356612 (nonrotating, luminous,
root32) reached 3 dynamical times with Mach RMS 0.0749, but total kinetic
energy is still growing at +0.717/t_dyn. Continue this case to 10 dynamical
times before deciding whether the initial convective growth saturates.

Core heating on/off is not FLD on/off: all these runs retain FLD. Rotation
comparisons also have different domain half-widths (1200 versus 1800 R_sun),
so equal root cell counts do not constitute a matched spatial-resolution
comparison. A matched-grid check remains necessary before attributing the
different amplitudes to rotation alone. Drift values from continuation-only
analyses are relative to that segment's first sample, not the original star.

The production stability decision still requires at least three undamped
dynamical times at the intended mesh.  A short run with small velocity is not
an acceptance test.  Reduced meshes are used only to reject poor model or
solver choices quickly before spending production-node hours.

For this star, one dynamical time is `470.06031` code units.  Stability means
bounded, statistically stationary convection rather than velocity decay to
zero.  The relevant checks are:

- no hydrodynamic or implicit-solver failure;
- no secular contraction, expansion, mass loss, or energy drift;
- bounded kinetic energy and Mach-number distributions over the final
  dynamical time;
- no growing coherent radial pulsation, distinguished from noncoherent
  convective motion.

## Mesh ladder

All stages retain the same tabulated material EOS, opacity, FLD coupling,
mixed-frame terms, fourth-order `4wz` hydrodynamics, mapped profile, and
softened-core physics.  Only the mesh is changed.

| stage | root cells | surface AMR | finest cell | core-radius cells | use |
|---|---:|---:|---:|---:|---|
| coarse screen | 16 | L1 | 18.75 R_sun | 3.5 | reject grossly unstable choices |
| medium screen | 32 | L1 | 9.375 R_sun | 6.9 | repeat promising choices and estimate resolution sensitivity |
| production | 64 | L2 | 4.6875 R_sun | 13.9 | final multi-dynamical-time decision |

The surface cell widths in the coarse and medium screens are respectively
`75` and `37.5 R_sun`, compared with `9.375 R_sun` in production.  They
therefore cannot validate photospheric transport or surface convection.  A
candidate that survives a reduced screen must still be rerun with the
production surface refinement.

The medium initial mesh in job `356528` has 176 MeshBlocks, versus 3744 near
the end of the production-resolution nonrotating run `355866`, a factor of
21.3 fewer.  It retains a CFL-limited step near `0.515` at CFL 0.3.  Its
measured throughput is suitable for approximately two dynamical times per
one-node 30-minute allocation after the reusable radiation-startup checkpoint
has been constructed.

## Execution protocol

1. Start directly at the CFL timestep when the first implicit solve converges
   cleanly.  The enlarged-core screens do not need the old 100-step
   `dt=1e-5` radiation ramp: their first CFL-limited steps converge in three
   Newton iterations.  Retain a capped-start comparison only when a new
   model, table, or coupling change fails this check.
2. Run the coarse model for at least three dynamical times.  Reject only a
   solver failure, a runaway, or a clear secular trend; do not reject bounded
   convection merely because Mach numbers grow from zero.
3. Repeat surviving changes on the medium mesh for at least three dynamical
   times.
4. Run the surviving nonrotating and rotating models for at least three
   undamped dynamical times on the production mesh before CE handoff.

The startup and restart wrappers record the repository path and binary,
input, profile, EOS, opacity and restart hashes together with the effective
FGMRES and timestep settings.  `WOR182_ATHENA_SHA256` can make a launch fail
before MPI startup if it points at a different build.  Independent run
directories are used for every comparison.  Restart input overlays are
opt-in because a generic input file can replace the reduced mesh dimensions
stored in a restart.

## Enlarged-core result

BSCF branch `wor182-coarse-core-screen-20261205` at commit `521b658`
provides an independent 8.0066-Msun cut model with a 128.88-Rsun support
radius.  Its gas mass differs from the 7.00-Msun model by `-0.334%` and its
binding energy by about `-5.8%`; this is an explicit outer-envelope-focused
model systematic, not a silent softening change.

Root-32 job `356548` tested the enlarged-core nonrotating profile without the
100-step radiation timestep ramp.  The first step used `dt=0.681` and the
implicit solve converged in three Newton iterations with at most nine FGMRES
iterations.  It reached `1.0248 t_dyn` in about 15 minutes on one shared
M-debug node.  At the endpoint:

- mass drift was `-3.49e-7`;
- source-adjusted energy drift was `-9.86e-5 |W|`;
- radial Mach RMS was `0.0230`;
- coherent radial kinetic energy was only `0.239%` of radial kinetic energy;
- mean-radius drift was `0.396%`;
- full and core-region force residuals were `0.00465` and `0.00484`.

The kinetic energies were still growing, so this one-dynamical-time result is
only a preflight.  At equal code time near 329, however, the enlarged-core
model had radial Mach RMS `0.0194` instead of `0.0485` and about one tenth the
radial kinetic energy of the original-core root-32 job `356528`.  This points
to resolved core force balance as a critical contributor to the original
transient.

Coarse root-16 job `356550` reached `3 t_dyn` in 9 minutes 15 seconds on two
nodes.  It remained conservative (mass drift `-4.26e-6`, source-adjusted
energy drift `-1.69e-4 |W|`) and its final flow was noncoherent convection:
radial Mach RMS `0.0850`, radial kinetic energy `1.73e-3 |W|`, and coherent
radial kinetic energy only `0.047%` of the radial component.  Its late kinetic
energy was still increasing, so fresh-start job `356584` extended the same
case to `6 t_dyn`.  It completed in 18 minutes 18 seconds with mass drift
`-6.61e-6` and source-adjusted energy drift `-2.18e-4 |W|`.  Over its final
dynamical time the radial kinetic energy was flat (`-0.0071/t_dyn`) and total
perturbation kinetic energy grew only `+0.042/t_dyn`; the coherent radial
fraction fell to `0.0038%`.  Nonradial kinetic energy and mean radius still
change slowly, so job `356604` extended the screen to `10 t_dyn`.  In the
final dynamical time its Mach RMS slope was `-0.0019/t_dyn`, total kinetic-
energy slope `+0.021/t_dyn`, nonradial kinetic-energy slope `-0.039/t_dyn`,
mean-radius slope `+0.0024/t_dyn`, and coherent radial fraction `0.025%`.
This is statistically stationary, bounded convection on the coarse mesh.
It remains a screening result rather than a photospheric validation.

The otherwise identical luminous root-16 job `356554` also completed
`3 t_dyn` in 9 minutes 22 seconds.  Injecting `1.1631598e5 L_sun` raised the
final radial Mach RMS to `0.1046`, the radial kinetic energy to
`2.49e-3 |W|`, and the mean-radius drift to `2.70%`.  The flow remains highly
noncoherent (`0.017%` coherent radial fraction), but the final-one-dynamical-
time kinetic-energy slope is `+0.415/t_dyn`; job `356601` therefore extends it
to `6 t_dyn` before deciding whether this is convective saturation or secular
heating-driven expansion.  Medium root-32 nonluminous continuation job
`356602` supplies the resolution check.

That root-32 nonrotating run reached `3 t_dyn` with radial Mach RMS `0.0320`,
radial kinetic energy `2.85e-4 |W|`, coherent radial fraction `1.5e-6`, and
only `0.050%` additional mean-radius drift from `1` to `3 t_dyn`.  Its radial
kinetic energy is about one sixth of the root-16 value, confirming that coarse
resolution amplifies the transient.  Job `356610` extended this promising
medium mesh to `6 t_dyn`.  It remained low amplitude (Mach RMS `0.0407`, total
kinetic energy `4.44e-4 |W|`, coherent radial fraction `0.012%`, mass drift
`-1.24e-6`), but its nonradial convection was still growing slowly.  Job
`356616` extends it to `10 t_dyn` to measure saturation.

At `6 t_dyn`, the luminous nonrotating case remained numerically robust but
had not become stationary: radial Mach RMS was `0.186`, total perturbation
kinetic energy grew `+0.121/t_dyn`, and mean radius grew `+0.0172/t_dyn` over
the final dynamical time.  The coherent radial fraction was only `0.188%`, so
this is not a coherent radial instability; it may be the envelope response to
continuous `1.1631598e5 L_sun` injection.  Job `356608` extended it to
`10 t_dyn`.  Over the final dynamical time Mach RMS, radial, nonradial and
total kinetic energy all declined, while the mean-radius slope fell to
`+0.0013/t_dyn`; the heated coarse model therefore also saturates rather than
running away.  Its local Mach numbers remain larger than desirable, so job
`356612` repeats the luminous nonrotating case on the root-32 mesh.

Rotating root-32 nonluminous job `356552` completed `3 t_dyn` in 18 minutes
34 seconds.  It is the strongest reduced-mesh result so far: mass drift
`-3.41e-7`, source-adjusted energy drift `-1.81e-4 |W|`, angular-momentum
drift `0.119%`, radial Mach RMS `0.0427`, and mean-radius drift `0.458%`.
Radial kinetic energy was statistically flat over the final dynamical time
(`-0.0196/t_dyn`), while nonradial kinetic energy continued to grow.  The
coherent radial fraction was only `0.114%`, so this is consistent with
developing convection rather than a radial runaway.  Job `356603` extended it
to `6 t_dyn`.  Over the final dynamical time, Mach RMS decreased
`-0.048/t_dyn`, total kinetic energy decreased `-0.0226/t_dyn`, nonradial
kinetic energy changed only `+0.0095/t_dyn`, and mean radius changed
`+1.7e-4/t_dyn`.  The coherent radial fraction was `0.043%`.  This is bounded,
statistically stationary convection in the rotating root-32 FLD model.

The corresponding rotating luminous job `356555` completed `3 t_dyn` with
mass drift `-4.40e-7`, angular-momentum drift `0.108%`, source-adjusted energy
drift `-1.94e-4 |W|`, radial Mach RMS `0.0602`, and coherent radial fraction
`0.0205%`.  Its kinetic energy was still growing from the initial equilibrium,
so job `356609` extended it to `6 t_dyn`.  In the final dynamical time total
kinetic energy changed only `+0.0071/t_dyn`, Mach RMS decreased
`-0.049/t_dyn`, mean radius changed `+0.0035/t_dyn`, and the coherent radial
fraction was `0.024%`.  Mass and angular-momentum drift from `3` to `6 t_dyn`
were `+1.7e-7` and `0.0318%`.  This is a statistically stationary rotating,
luminous FLD model on the root-32 mesh; job `356614` extends it to `10 t_dyn`.

## Restart rank-count failure

The first reduced-model continuation attempts failed during MPI startup, not
in the fluid or FLD solve.  A one-rank read proved the files were intact.
With 56 ranks, the invalid MPI tag was `-2047`, corresponding to a neighbor
local ID of `-1`.  Restart files preserve measured, heterogeneous MeshBlock
costs; the greedy load balancer could consume too many blocks on high ranks
when the block count was only slightly larger than the rank count, leaving
some ranks absent from `ranklist` and their `nslist` entries uninitialized.

Commit `9b741786e` forces the assignment to retain at least one MeshBlock for
every remaining rank and explicitly rejects an incomplete assignment.  Jobs
`356599` (56 ranks) and `356600` (112 ranks) both reloaded the same 120-block
checkpoint with collective MPI-IO and advanced two steps.  Independent
restart reads remain available as a diagnostic, but are not needed for this
failure.  Subsequent continuation jobs use `356600` as their short-queue
preflight and pin binary SHA-256
`6615c99853f5fb45c22dc87f795ecd47a54150d50daf435f97c4dec2a9a983b0`.
