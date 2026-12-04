# FLD verification and application error audit (2026-12-04)

**Scope and provenance.** This is an analysis record for WOR-205, 206, 207, 208, 119, and 209, plus the solver limits requested in WOR-204. It does not alter the publication candidate source or the paper repository. The independent analysis branch starts at document commit `a1f1e1c7dd16e3fa21099e3a3789e8f461e385ac`; its unmodified `src/` tree is `746a47b858197419a21ad9662da3c6f3a92b5487`. All code changes used for the closed-box A/B and diagnostic were made in disposable build copies; their patches are saved here. Numerical results are in [results.json](results.json), [solar_snapshot_results.json](solar_snapshot_results.json), [mach5_cell_average.json](mach5_cell_average.json), and [manifest.json](manifest.json). Compressed run logs and effective inputs are in [logs/](logs/). Original HDF5 fields remain in the archived/local paths recorded in those files, rather than being copied into Git.

**Interpretation levels.** “Identified” means a same-source A/B or a measured discrete balance closes the causal chain. “Constrained” means saved-data or control results bound an effect without isolating every mechanism. No new large HPC simulation was run. The 96/48 km convection snapshots were read from the already selected XD jobs using one reused SSH connection.

**Issue links:** [WOR-204](https://linear.app/work-on-fld/issue/WOR-204), [WOR-205](https://linear.app/work-on-fld/issue/WOR-205), [WOR-206](https://linear.app/work-on-fld/issue/WOR-206), [WOR-207](https://linear.app/work-on-fld/issue/WOR-207), [WOR-208](https://linear.app/work-on-fld/issue/WOR-208), [WOR-119](https://linear.app/work-on-fld/issue/WOR-119), [WOR-209](https://linear.app/work-on-fld/issue/WOR-209).

## WOR-205 — closed-box conservation (identified)

### Reproduction and controls

WOR-64 used `nrfld_advect_radiation_pulse` in an 8³ one-block periodic box, RK2/PLM, density 1.2 g cm⁻³, gas temperature 10⁷–1.2×10⁷ K, initially non-equilibrium radiation temperature factor 1.1, mixed-frame force/work and radiation advection, fixed λ=1/3, FGMRES restart 20, relative true-residual target 10⁻⁸, and Newton target 10⁻⁸. The archived executable SHA-256 is `6b7f6a7785e4ea298403fd41032b8b44a127b56bce7e457a84f40959eecf6281`. Its archived `input.used` states `tlim=0.1,nlim=12`, but the archived run was driven with effective command-line `tlim=1,nlim>28`; the distinction matters for reproduction. The analysis used `time/tlim=1 time/nlim=1000`. The frozen candidate build is recorded in [manifest.json](manifest.json).

The history callbacks integrate conserved density `u(IDN)` and gas plus radiation total energy over cell volumes in cgs. The history format is `%.16e` (double). HDF5 fields in the archived build are single precision and were not used to measure 10⁻⁷ drift. The mass diagnostic starts at 9.6 g. WOR-202's approximately 10⁻¹⁴ result comes from the later fixed task schedule, and includes a different smooth 277-step/`t=10` box plus a separate high-`E_r/e_g` one-step test; it should not be treated as a matched physics/initial-state comparison. Its [source record](../wor202_adaptive_backward_retry_20261204.md) documents the parameters and conservation values.

| Run | Final ΔM/M | Final ΔE/E | Maximum absolute ΔM/M, ΔE/E |
| --- | ---: | ---: | ---: |
| WOR-64 archive, 28 steps | 9.1880×10⁻⁸ | 1.4962×10⁻⁷ | 1.0568×10⁻⁷, 1.7203×10⁻⁷ |
| Frozen schedule, same input, 28 steps | 1.85×10⁻¹⁶ | −2.52×10⁻¹⁵ | 7.59×10⁻¹⁵, 7.56×10⁻¹⁵ |
| Frozen source with only three historical task dependencies restored, 28 steps | 9.3424×10⁻⁸ | 1.5214×10⁻⁷ | 1.0723×10⁻⁷, 1.7456×10⁻⁷ |

The three-line reversal is [old_schedule_ab.patch](old_schedule_ab.patch). The [temporary mass ledger](mass_ledger_diagnostic.patch) instrumented `Hydro::AddFluxDivergence` in two otherwise identical two-cycle builds. In the old schedule, RK stage 2 of cycle 1 has periodic net density face flux `−1.83982681976305×10⁻⁵` code units. Its stage weight `0.0176968468533` predicts `ΔM=+3.25591334659802×10⁻⁷` code units; the measured increment is `+3.25591334525421×10⁻⁷`, a 1.34×10⁻¹⁶ code-unit residual. The frozen schedule gives zero net face flux at this stage. The earlier stages give zero net flux in both. This identifies the non-cancelling explicit hydro face update as the mass-error entry point, after the old graph allowed radiation boundary/ghost state to be refreshed before the mixed-frame source was complete. The next RK reconstruction could use stale radiation state on one side of a periodic face. The A/B also reproduces the energy drift, so the scheduling fault explains its magnitude; a complete per-operator energy ledger was not collected, and its separate explicit/source contributions remain unquantified.

The radiation exchange, diffusion, radiation work, and mixed-frame source do not directly write density in this implementation. A floor event was not directly logged, but density remains many orders above the default floor; moreover the exact face-flux balance closes the observed mass step, leaving no unresolved density contribution from primitive recovery or floors in that step. Changing Newton tolerance did not remove the historical drift. The old graph is absent from the frozen source, so no additional source fix or published-run rerun is indicated. This is a **historical implementation defect**, not an inherent conservation property of FLD. The plot [closed_box_schedule_ab.png](closed_box_schedule_ab.png) compares the trajectories.

**Paper-ready statement.** “The earlier ∼10⁻⁷ periodic-box drift was traced to task ordering that made the stage-two periodic mass flux non-cancelling. A three-dependency A/B reproduces the drift; the frozen schedule conserves mass and gas-plus-radiation energy to roundoff in the same 28-step case.”

## WOR-206 — 3D thermal wave (front discrepancy identified; profile error constrained)

### Reference assumptions and controls

[Zhang et al. (2011), §6.3](https://ccse.lbl.gov/Publications/wqzhang/castro2.pdf) used a deposited-energy hot spot in a (−200,200)³ cm domain, 10⁻⁶ K ambient, ρcᵥ=0.05, κP=10⁶ cm⁻¹, χR=10⁻³√(T/K) cm⁻¹, disabled hydro, λ=1/3, 128³ uniform/AMR, growing time steps, and assessed at 0.006 s. The present test is an *adaptation*: a 1 K ambient, the similarity profile initialized at `t_init=10⁻⁶ s`, N=32 or 64, and a 10⁻⁷ s evolution with nominal `dt=10⁻⁹ s`. Its analytic profile assumes local thermal equilibrium and gas energy dominance. It is not a direct reproduction of Zhang's numerical setup.

The archived and locally reproduced N=32 fields agree at the saved precision. The quoted “front” is an interpolated radial shell/temperature-contour estimator. Applying **the same sampling and estimator to the analytic profile** removes almost all of the apparent continuum-front mismatch:

| Grid | Numerical front (cm) | Same-grid sampled analytic (cm) | Continuum analytic (cm) | Evolution residual (cm) | Nominal discrepancy from continuum (cm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32³ | 68.9190 | 68.8797 | 55.4804 | +0.0393 | +13.4386 |
| 64³ | 59.7184 | 59.6050 | 55.4804 | +0.1134 | +4.2381 |

Thus estimator/grid sampling accounts for 99.7% and 97.3% of the nominal discrepancy. This is a comparison artifact, not a measured physical front-speed error. The 32³ normalized contrast L1 is 0.0162964; 64³ gives 0.0086830, so profile errors still decrease with resolution. The 32³ frozen-source controls hold everything else fixed:

| N=32 control | Front (cm) | Contrast L1 | 95th percentile near-front `|T_g−T_r|` (K) | Relative energy drift |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 68.9190430 | 0.01629638 | 3.7439 | 1.24×10⁻¹⁶ |
| `dt/2` | 68.9190465 | 0.01629377 | 3.7452 | 6.21×10⁻¹⁶ |
| `κP×10` | 68.9190428 | 0.01629638 | 0.6288 | 4.97×10⁻¹⁶ |

At 10 K, the linearized exchange time `ρcᵥ/(4 c κP a T³)≈5.5×10⁻⁸ s`, comparable with the evolved duration. Finite exchange explains measurable gas/radiation disequilibrium, while increasing κP tenfold changes the front by only 2.5×10⁻⁷ cm. Halving `dt` changes it by 3.4×10⁻⁶ cm. These controls reject finite exchange and current time-step error as leading causes of the *front-location* discrepancy. Spatial truncation, reference-solution assumptions, and finite HDF precision can still affect the profile shape; they have not been fully separated. The archived N=64 history shows `−3.81×10⁻⁷` energy drift despite the N=32 controls conserving to roundoff; this separate N=64 anomaly remains open and should not be silently pooled with N=32. See [thermal_wave_front_controls.png](thermal_wave_front_controls.png).

**Paper-ready statement.** “For the adapted thermal-wave test, most of the apparent front offset is generated by comparing a shell-interpolated numerical contour with the continuum similarity radius. On a matched grid and estimator the residual is 0.04 cm at 32³ and 0.11 cm at 64³; the remaining temperature-profile L1 decreases with resolution.”

## WOR-207 — optically thin streaming (constrained by 13 archived cases)

WOR-59's 13-case archive at `/mnt/d/output/rad/wor59_convergence_20261104` is the source. It uses a step in radiation energy, χR=10⁻⁷ cm⁻¹ and near-saturated λR (front median ∼0.9999995). At N=128, reducing `dt` from 1.303×10⁻¹¹ to 1.303×10⁻¹² to 2.606×10⁻¹³ s changes the 50% contour delay relative to `x₀+ct` from 8.43 to 2.87 to 1.95 cm, and the 10–90% width from 20.50 to 9.26 to 7.30 cm. At the middle time step, N=128/256/512 gives delays 2.87/1.92/1.47 cm and widths 9.26/6.18/4.16 cm. The fixed-`dt` comparison is less monotone (aligned-interface delays 3.03/2.76/2.72 cm; unaligned N=256/512 2.60/2.76 cm), demonstrating a measurable initial-grid-placement effect. A farther right boundary moved the front only ∼0.0044 cm; solver tolerance tightening did not visibly alter the profile.

For positive monotone E in the saturated 1D continuum limit, `F≈cE` and the local equation resembles `∂tE+c∂xE=0`. The code instead freezes the limiter/face diffusion coefficient from the previous state and solves an implicit face-gradient operator, `Fᶰ⁺¹ᵢ₊½=−Dᶰᵢ₊½(Eᶰ⁺¹ᵢ₊₁−Eᶰ⁺¹ᵢ)/Δx`. Even with λR≈1 this discrete operator is not the exact upwind translation operator; lag, implicit time integration, and averaging across a discontinuity smear and delay the contour. For *ideal backward-Euler upwind advection only*, a modified-equation expansion gives `ν_num≈cΔx(1+C)/2`, where `C=cΔt/Δx`; this illustrates why larger `dt` broadens a front but is not a fitted coefficient for the nonlinear FLD stencil. The separate contribution of lagged coefficients is unmeasured. `x₀+ct` is a kinematic benchmark, not a general exact FLD solution. See [time-step plot](streaming_timestep_delay.png) and [archived profiles](streaming_saved_profiles.png).

No source correction is justified by these data. Users should resolve their front and time step for optically thin transients and should not claim exact free-streaming transport from FLD. **Paper-ready statement:** “The optically thin benchmark approaches the kinematic front as both spatial and temporal resolution increase, but its implicit, coefficient-lagged FLD stencil produces measurable front delay and width at finite resolution; the kinematic front is a reference, not a general FLD exact solution.”

## WOR-208 — Mach 5 radiative shock (cell-average contribution measured)

WOR-186 located the apparent +98.82 K upstream temperature point in a mixed shock cell after subcell alignment; the neighboring −3.11 K point is a one-cell shock-capturing/grid-phase artifact. The implicit FLD update heated rather than created that small dip. WOR-100's archived N=2048/4096 uniform/AMR shock profiles and semianalytic reference are retained in its run directory. A new read-only integration of the semianalytic point profile over the **same finest AMR cell** at the spike gives:

| At AMR peak cell x=0.732421875 cm, width=1.46484375 cm | Temperature |
| --- | ---: |
| Numerical cell value | 1045.4795 K |
| Semianalytic point value at cell center | 1066.7582 K |
| Semianalytic cell mean | 1062.8549 K |

The same-cell gap falls from 21.2787 K to 17.3754 K; averaging alone explains **18.3%** of it. The remaining 17.38 K may combine shock subcell phase, capture width, time discretization and reference assumptions. The spike spans only about two finest cells; these effects cannot be cleanly apportioned from a single saved final state. The continuum reference maximum (1077.10 K) is a different comparison and must not be substituted for the same-cell point baseline. See [mach5_cell_average.png](mach5_cell_average.png) and the reproducer `shock_reference_cell_average_20261204.py`. No large new shock run is warranted until a saved time/phase-matched cell-average comparison is exhausted.

There is no demonstrated new solver defect here. For publication, compare numerical cell averages with averaged reference values, register the shock subcell position, and quote a local resolution uncertainty. **Paper-ready statement:** “At the Mach 5 spike, reference cell averaging reduces the same-cell discrepancy by 18%, while the unresolved remainder is sensitive to the approximately two-cell shock structure and its placement.”

## WOR-119 — strong-equilibrium shock tube (constrained)

The saved strict-Newton/FGMRES high-resolution series compares FLD N=64…1024 with Rad-EoS N=4096; the Rad-EoS N=2048/4096 difference quantifies reference uncertainty. Final relative L1 values:

| Cells | Density | Velocity | Total pressure | Radiation energy |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.10044 | 0.03804 | 0.01676 | 0.02139 |
| 128 | 0.06111 | 0.01921 | 0.00906 | 0.01304 |
| 256 | 0.03298 | 0.00954 | 0.00411 | 0.00658 |
| 512 | 0.01868 | 0.00467 | 0.00207 | 0.00358 |
| 1024 | 0.01840 | 0.01142 | 0.00311 | 0.00358 |
| Reference N2048 vs N4096 | 0.00150 | 0.00065 | 0.00027 | 0.00037 |

The N=1024 deterioration is concentrated at the late right-moving shock (x≈0.70–0.80); at `t=0.05` the trend was monotone. Halving CFL at N=1024 lowers the final velocity L1 from 0.01142 to 0.01047 and pressure L1 from 0.00311 to 0.00293, but does not recover the N=512 values. Thus time error contributes, but shock capture/phase and differing finite-diffusion physics remain candidates. At N=512, the maximum `|E_r−aT_g⁴|/(aT_g⁴)` is 2.28×10⁻⁷: finite **thermal** disequilibrium is far too small to account for percent-level profile differences. This does not rule out finite radiative diffusion or hydrodynamic shock-capturing error. [Convergence plot](shock_tube_saved_convergence.png) uses the saved summary. No new computation was necessary.

Use Rad EoS as a controlled comparison, with its own resolution error, not as an exact pointwise reference for FLD at a discontinuity. The current evidence does not call for a source change. **Paper-ready statement:** “The strong-equilibrium shock-tube L1 error falls through N=512 and then becomes sensitive to the late shock position at N=1024; measured thermal disequilibrium is too small to explain the percent-level profile difference.”

## WOR-209 — convection resolution dependence (opacity mechanism quantified, flux attribution open)

The paper-selected 96 km XD job 344177 at t=90000 s and its refined 48 km continuation job 344424 at t=97000 s are **different physical snapshots**. Both use the material EOS and same recorded Rosseland opacity table, lower boundary `rempel_hd2`, `bottom_heating=0`, inflow entropy `1.6625×10⁹`, upper radiative `alpha=0.56`, and top-face opacity reconstruction enabled. The adopted fields are remote `wor91_nata_material96_long_344177.{prim_full,uov_full}.00664.athdf` and `wor91_material48_long_344424.{prim_full,uov_full}.00678.athdf`, copied into the isolated local raw directory. The opacity table SHA-256 and snapshot hashes are in [solar_snapshot_results.json](solar_snapshot_results.json). The vertical mean `ρ`, `T`, `ρκ_R`, and optical-depth curves are plotted in [solar_rho_mean_cgs.png](solar_rho_mean_cgs.png), [solar_T_mean_K.png](solar_T_mean_K.png), [solar_sigma_mean_cm_inv.png](solar_sigma_mean_cm_inv.png), and [solar_tau_mean.png](solar_tau_mean.png).

| Quantity at uppermost cell | 96 km | 48 km |
| --- | ---: | ---: |
| Mean `ρ` (g cm⁻³) | 2.4441×10⁻⁷ | 2.6204×10⁻⁷ |
| Mean `T` (K) | 5180.6 | 4979.2 |
| `κ_R(⟨ρ⟩,⟨T⟩)` (cm² g⁻¹) | 0.2832 | 0.2565 |
| `⟨κ_R(ρ,T)⟩` (cm² g⁻¹) | 0.3049 | 0.2688 |
| `⟨ρκ_R⟩` (cm⁻¹) | 7.6533×10⁻⁸ | 7.1693×10⁻⁸ |
| Mean upper cell `Δτ_R` | 0.7347 | 0.3441 |
| Mean second cell `Δτ_R` | 11.846 | 1.425 |
| Mean `τ_R≈1` height (Mm) | 1.46787 | 1.46380 |

Evaluating opacity at the horizontally averaged state understates the actual top-layer `⟨ρκ_R⟩` by 9.55% (96 km) and 6.26% (48 km). A log-linear top half-cell reconstruction gives mean top-face/outer-cell optical-coefficient ratios of 0.576 and 0.734, so the face value is sensitive to vertical reconstruction. A saved-state estimate for the highest *internal* face gives mean `D`=5.14×10¹⁶ and 6.21×10¹⁶ cm² s⁻¹, but it is not the actual implicit lagged face coefficient or the radiative boundary flux. The table axes were checked against known mean-state opacity values before interpolation.

To isolate discretization from changing convection, the **same 48 km snapshot** was averaged in 2×2×2 blocks and opacity recomputed on the resulting 96 km state. In the upper layer, `σ(⟨ρ⟩_{block},⟨T⟩_{block})/⟨σ(ρ,T)⟩_{block}` averages 0.8077 (5–95%: 0.589–0.892), whereas the all-cell ratio is 0.9786. Nonlinear opacity averaging therefore creates an approximately 19% top-layer optical-coefficient effect even when the convection state is fixed. This is an ingredient in the flux-resolution dependence, **not a 19% prediction for the top flux**.

The archived window means are top radiative flux 1.014868 versus 0.869515 `F_⊙`, top total flux 1.019161 versus 0.897719, and bottom total inflow 1.019632 versus 0.899012 for 96/48 km. Storage and flux-balance residuals are small on these windows, so the lower boundary also supplies different energy to the two evolving states. The upper boundary position, inflow entropy, grey closure, and different convective stratification are competing effects. The saved HDF5 snapshot lacks the actual per-face lagged `D`, boundary face reconstruction, and flux budget by column; hence no unique fraction of the ∼14% top radiative-flux difference can be assigned to opacity interpolation. A targeted read-only face-coefficient dump from a **saved restart**, if permitted by the production checkpoint format, would close this attribution without rerunning a long solar trajectory. No current source correction is established. **Paper-ready statement:** “The 96/48 km solar flux difference coincides with a photospheric optical-depth change and strong nonlinear opacity-averaging sensitivity; the current snapshots do not separate this discrete effect from changes in the convective state and lower-boundary supply.”

## WOR-204 — solver applicability audit

**Lagged coefficients.** The limiter/opacity coefficients are frozen within an implicit solve and updated between steps. WOR-59 shows that the resulting implicit stencil differs from exact streaming transport, but the saved controls did not independently toggle the lag while retaining the same time/space method. WOR-30's cache ON/OFF gave matching histories/fields; that tests reuse, not the physical lag approximation. There is no measured case here that attributes an accuracy or convergence failure *uniquely* to lagged coefficients.

**What FGMRES fixes.** WOR-25/54 show native FGMRES+MG succeeding on fixed and variable coefficient Test C, including tested AMR interfaces where MG-alone/other nonlinear paths failed. In WOR-203's collapse linear system, restart 40/max 300 stopped at recomputed true residual 3.77×10⁻⁸ against 2×10⁻⁸. Restart 80 converged in 94/136 iterations at 1.90/1.95×10⁻⁸, with basis memory growing from about 39.8 to 79.1 MB. Another saved AMR study found restart 80 required 207 rather than 257 iterations at restart 40; restart 160 took longer than 120 despite similar iterations. Increase restart when the Krylov subspace is limiting and memory permits, then confirm *true* residual.

**What it does not fix.** A strong table-opacity/EOS AMR case in WOR-54 still stopped at 3.88×10⁻⁸ with restart 80, three MG cycles and 600 iterations; fixed Rosseland opacity allowed a short strict run. This points to coefficient variation/linearization or precision limitations rather than restart alone. WOR-202's high radiation-to-gas energy ratio (∼1001–1177) exhausted the ordinary gas-normalized Newton backtracking even when the Schur solve met its true-residual target. The frozen source contains a guarded backward-score retry; it converged this one-step test while retaining the ordinary total-energy residual and positivity checks. Historical paper figures did not use the retry, and production restart timing showed about 3–6% FLD-time overhead even when no retry fired; see [WOR-202 record](../wor202_adaptive_backward_retry_20261204.md). WOR-123's opt-in inexact schedule reduced one RSG run's 2845 FGMRES iterations to 1847 and wall time 22:43 to 15:55 but increased some Newton work; it is not a blanket default.

**Recommended settings and boundaries.** The frozen source defaults to native `linear_solver=fgmres`, `fgmres_threshold=1e-8`, restart 20, max iterations 200, and one MG V-cycle; in 3D the preconditioner defaults to `mg_vcycle`, while low-dimensional selection defaults to Jacobi. These are source defaults, not claims about every historical effective input. Set solver/preconditioner explicitly for publication runs, monitor recomputed true Schur residual, Newton cell/energy scores, positivity and conservation, and retain `failure_policy=abort`. The recorded collapse setting used target 2×10⁻⁸, restart 40, max 300, two V-cycles. Restart 80 is an evidence-based option for subspace stagnation if memory is available. An opt-in bounded precision floor/inexact criterion should be reported explicitly; it is not equivalent to strict 10⁻⁸ convergence. Table-EOS domain/derivative policies, opacity units and strong gradients require case-specific checks. The selected conservative AMR interface and restart cases have finite validation; arbitrary multilevel problem generators, new boundary combinations, PPM/high-order FLD paths, and general curvilinear geometry do not share the same qualification. See [user guide](../fld_user_guide_draft.md) and [reproducibility manifest](../fld_reproducibility_manifest_20261204.md).

**Separate physical closure limits.** Grey FLD does not represent angular streaming or spectral transport, and an optically thin contour should not be interpreted as an exact free-streaming characteristic. These are closure/model limits even with a converged solver. The historical closed-box drift was a fixed task-graph implementation bug. Thermal-wave shell sampling, shock cell averaging, and solar opacity reconstruction are comparison/discretization issues, with the remaining limits stated above.

## Reproduction

The scripts are [fld_error_audit_20261204.py](../../tst/nrfld_validation/fld_error_audit_20261204.py), [plot_saved_error_summaries_20261204.py](../../tst/nrfld_validation/plot_saved_error_summaries_20261204.py), [shock_reference_cell_average_20261204.py](../../tst/nrfld_validation/shock_reference_cell_average_20261204.py), and [solar_snapshot_opacity_audit_20261204.py](../../tst/nrfld_validation/solar_snapshot_opacity_audit_20261204.py). Each has `--help`; the analysis expects `python3` with NumPy, h5py, and Matplotlib. The new closed-box and thermal-wave binaries/inputs/logs/HDF hashes are recorded in [manifest.json](manifest.json), while the adopted solar table and HDF hashes are recorded in [solar_snapshot_results.json](solar_snapshot_results.json). Source SHA and the A/B diagnostic patch are sufficient to rebuild the temporary instrumented binaries. The raw local run directory is `/home/kosuke/simulation/fld_error_runs_20261204`. Archived WOR-59, WOR-64, WOR-100, WOR-119, WOR-186, WOR-202/203, and solar WOR-91/174/109/110/72/74/176/190 records retain their original issue-level provenance; this report does not overwrite them.
