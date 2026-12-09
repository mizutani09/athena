# WOR-222: Gaussian diffusion timestep sensitivity

Status: nine common-time runs complete and validated; a finer fixed-grid time-reference sequence (`q=0.0625,0.03125,0.015625`) is queued on XD. The current Figure candidate and CSV reflect only completed runs. Production source and defaults were not changed.

## Definition and experiment

The paper Figure 3 axis is exactly the radiation diffusion number

`q = D₀ Δt/Δx²`, with `D₀=c/(3σ_R)` and `σ_R=ρκ_R`.

This is the usual optically thick `D_rad Δt/Δx²` for the test's fixed limiter `λ=1/3`. For variable FLD, `D=cλ/σ_R`; the local value differs from `q` and requires the *lagged face* limiter and opacity to evaluate exactly. A large `q` can be stable under implicit stepping while still giving measurable temporal error.

The fixed-source `nrfld_diff` Gaussian setup uses `N_x=512`, transverse 8×8 cubic cells, 8³ MeshBlocks, XD2000 8 MPI ranks, oneAPI `-O3`, double solver and double HDF, radiation-only diffusion, analytic ghost cells at x boundaries, and the same physical end time `T=0.0078179084812066892` code units. The gas is explicitly fixed using the existing `hydro/active=fixed` runtime option; a pilot showed its final profile agrees with the evolving-but-static gas configuration at q=4 to float-HDF precision. This avoids the ordinary 3-D RK2 CFL cap, which otherwise silently limited the requested q=64 to about 24.8. All cases use exact `Δt=T/N_steps`; the requested q, measured per-step dt, and final HDF time are checked from the logs. The adopted FGMRES+MG threshold is `10⁻¹⁰`, Newton threshold `10⁻¹¹`. Source commit: `54494e9ee31c8abf87e2a7b9429748516383dd5d`, src tree: `62db17d416cd7f2e733b134d95f939a7c33746cf`.

The original Gaussian PGen assigns an **analytic point value** at each cell center at initial finite time `t₀`. We compare the final numeric value with both the analytic point profile and its cell average. The point-versus-average relative L1 difference on the final grid is `5.70e-6`; it is a distinct spatial/reference-definition contribution. All profiles are also compared with the finest completed *numerical* profile at identical mesh and physical time; that finite-step profile is not declared the exact semidiscrete solution.

## Completed measurements

| q | Steps | Relative L1 vs analytic point | Relative L1 vs q=0.25 solution | Successive-step L1 |
|--:|--:|--:|--:|--:|
| 0.25 | 5120 | 1.44106e-5 | reference | — |
| 0.5 | 2560 | 2.30553e-5 | 8.64472e-6 | 8.64472e-6 |
| 1 | 1280 | 4.03411e-5 | 2.59306e-5 | 1.72858e-5 |
| 2 | 640 | 7.48984e-5 | 6.04878e-5 | 3.45574e-5 |
| 4 | 320 | 1.43955e-4 | 1.29545e-4 | 6.90575e-5 |
| 8 | 160 | 2.81840e-4 | 2.67430e-4 | 1.37887e-4 |
| 16 | 80 | 5.56698e-4 | 5.42288e-4 | 2.74864e-4 |
| 32 | 40 | 1.10281e-3 | 1.08840e-3 | 5.46145e-4 |
| 64 | 20 | 2.18096e-3 | 2.16655e-3 | 1.07825e-3 |

The successive-step differences scale as q^0.9945 over q=1–64, a clean first-order temporal diagnostic that does not rely on cancellation with the spatial error. The analytic-point L1 error keeps decreasing down to q=0.25; no small-q increase appears on this Nx=512 sequence. The q=0.25 error is still about 2.5 times the point/average reference difference, so a fully resolved spatial floor is not yet measured. The additional finer runs aim to bound it. The q=64 calculation is stable and converged, but its analytic error is 151 times the q=0.25 error.

All nine runs reached the common final time with 2–3 Newton iterations per physical step, every recorded true FGMRES residual below its `10⁻¹⁰` target, maximum final Newton max norm `6.01e-12`, positive finite radiation energy, and no relaxed/inexact acceptance or breakdown. The maximum true linear residual across the run set is `9.99e-11`. The domain-integrated radiation sum decreases because analytic Dirichlet boundary values allow outflow; the analytic Gaussian also loses `0.199474%` over this finite domain. At q=0.25 the numerical loss is `0.199598%`, giving a final finite-domain sum mismatch `−1.24e-6` relative to the analytic profile. Thus the raw sum decrease is not a conservation violation. A direct boundary-flux ledger was not instrumented here, so no stronger flux-balance claim is made.

The `launcher_wall_s` values in the CSV include startup and output and vary with shared-node load; they are runtime receipts, not a performance comparison. The q=0.25 case ran separately on job 359820 with the **same binary** as job 359771 after the 30-minute test-queue window. Raw input, Slurm job script, module/build/binary SHA, logs and HDF are retained under `/home/kosuke/simulation/wor221_226_runs_20261209/wor222_sweep_job359771` and `wor222_q0p25_job359820`. The analysis uses a symlink in the former directory to the separate q=0.25 receipt; no original output was overwritten. `wor222_analyze.py`, `wor222_error_metrics.csv`, `wor222_profiles.csv`, and `wor222_temporal_error.pdf` reproduce the displayed results.

## Application diffusion-number proxy

The accepted c22540 collapse snapshot (WOR-220) has 4,179,456 active cells. Using its actual HST step duration and the accepted Rosseland-opacity table, `wor222_collapse_diffusion_proxy.py` evaluates the **optically thick cell-centered proxy** `q₀=cΔt/(3ρκ_RΔx²)` rather than an inferred face coefficient. The distribution is median `1.888`, p90 `14.79`, p95 `32.80`, p99 `60.86`, maximum `117.45`. It varies strongly with AMR level (level 1 median `35.7`; level 21 median `2.06e-8`). The output CSV gives all level-wise counts and percentiles. At identical local opacity and spacing, `λ≤1/3` would make this an upper bound, but face averaging and lagged coefficients prevent a strict cell-to-face bound from this snapshot. This distribution must not be presented as actual solver face diffusion numbers. The snapshot's HDF time is float32 rounded, so the exact accepted cycle-22540 dt was taken from the matching history row and trajectory receipt. The opacity table SHA-256 is `d92fc783ad12b89fa602fbbcb1e86243e63a2a728f661e39535fa633705da377`. Collapse used a separate opt-in HLLE application lineage, not the fixed publication solver binary. Convection is deliberately excluded here per the user's scope instruction.

Suggested caption: *Relative L1 error of the one-dimensional Gaussian radiation-diffusion profile at fixed Nx=512 and final physical time. The left panel distinguishes the analytic point reference used to initialize the test from the exact cell-average reference. The right panel compares each numerical solution with the finest-step solution and with its next finer timestep. The nearly first-order successive differences show temporal convergence without interpreting the analytic-error floor as a solver failure.*

Suggested Discussion text: *Implicit FLD remains stable at diffusion number q=64 in this test, but its Gaussian-profile error is 2.18×10⁻³, compared with 1.44×10⁻⁵ at q=0.25. Fixed-grid successive-timestep differences scale nearly linearly with dt. Local diffusion numbers in applications can be broad and must be interpreted alongside the physical timescales and the face-dependent FLD limiter.*

Adoption: the common-time time-step figure and qualified collapse proxy are paper candidates. Retain the existing Figure 3 adoption until the author reviews the extended q-range, axis definition and possible replacement; no automatic paper value change.
