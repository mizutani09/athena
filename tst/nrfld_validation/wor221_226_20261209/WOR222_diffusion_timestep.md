# WOR-222: Gaussian diffusion timestep sensitivity

Status (2026-12-09 17:02 JST): all twelve common-time runs, including the finer fixed-grid sequence in XD job 359833, completed and passed numerical checks. The 12-point Figure, CSV and Richardson-extrapolated time reference are available. Production source and defaults were not changed.

## Definition and experiment

The paper Figure 3 axis is exactly the radiation diffusion number

`q = D₀ Δt/Δx²`, with `D₀=c/(3σ_R)` and `σ_R=ρκ_R`.

This is the usual optically thick `D_rad Δt/Δx²` for the test's fixed limiter `λ=1/3`. For variable FLD, `D=cλ/σ_R`; the local value differs from `q` and requires the *lagged face* limiter and opacity to evaluate exactly. A large `q` can be stable under implicit stepping while still giving measurable temporal error.

The fixed-source `nrfld_diff` Gaussian setup uses `N_x=512`, transverse 8×8 cubic cells, 8³ MeshBlocks, XD2000 8 MPI ranks, oneAPI `-O3`, double solver and double HDF, radiation-only diffusion, analytic ghost cells at x boundaries, and the same physical end time `T=0.0078179084812066892` code units. The gas is explicitly fixed using the existing `hydro/active=fixed` runtime option; a pilot showed its final profile agrees with the evolving-but-static gas configuration at q=4 to float-HDF precision. This avoids the ordinary 3-D RK2 CFL cap, which otherwise silently limited the requested q=64 to about 24.8. All cases use exact `Δt=T/N_steps`; the requested q, measured per-step dt, and final HDF time are checked from the logs. The adopted FGMRES+MG threshold is `10⁻¹⁰`, Newton threshold `10⁻¹¹`. Source commit: `54494e9ee31c8abf87e2a7b9429748516383dd5d`, src tree: `62db17d416cd7f2e733b134d95f939a7c33746cf`.

The original Gaussian PGen assigns an **analytic point value** at each cell center at initial finite time `t₀`. We compare the final numeric value with both the analytic point profile and its cell average. The point-versus-average relative L1 difference on the final grid is `5.70e-6`; it is a distinct spatial/reference-definition contribution. All profiles are compared with the finest *numerical* profile and with a first-order Richardson-extrapolated time reference `u₀ ≈ 2u(q=0.015625) − u(q=0.03125)` on the same grid. An independent extrapolation from `q=0.03125,0.0625` differs in relative L1 by `1.51e-11`. This is strong time-convergence evidence, not a proof of exact spatial accuracy or an exact analytical solution of the discrete operator.

## Completed measurements

| q | Steps | L1 vs analytic point | L1 vs analytic cell average | L1 vs extrapolated time reference | Successive-step L1 |
|--:|--:|--:|--:|--:|--:|
| 0.015625 | 81920 | 6.3051e-6 | 1.1350e-5 | 5.4040e-7 | — |
| 0.03125 | 40960 | 6.8455e-6 | 1.1848e-5 | 1.0808e-6 | 5.4040e-7 |
| 0.0625 | 20480 | 7.9263e-6 | 1.2847e-5 | 2.1616e-6 | 1.0808e-6 |
| 0.25 | 5120 | 1.4411e-5 | 1.8974e-5 | 8.6459e-6 | 6.4843e-6 |
| 0.5 | 2560 | 2.3055e-5 | 2.7463e-5 | 1.7291e-5 | 8.6447e-6 |
| 1 | 1280 | 4.0341e-5 | 4.4634e-5 | 3.4576e-5 | 1.7286e-5 |
| 2 | 640 | 7.4898e-5 | 7.9121e-5 | 6.9134e-5 | 3.4557e-5 |
| 4 | 320 | 1.4396e-4 | 1.4814e-4 | 1.3819e-4 | 6.9057e-5 |
| 8 | 160 | 2.8184e-4 | 2.8601e-4 | 2.7608e-4 | 1.3789e-4 |
| 16 | 80 | 5.5670e-4 | 5.6086e-4 | 5.5093e-4 | 2.7486e-4 |
| 32 | 40 | 1.1028e-3 | 1.1070e-3 | 1.0970e-3 | 5.4615e-4 |
| 64 | 20 | 2.1810e-3 | 2.1851e-3 | 2.1752e-3 | 1.0783e-3 |

The error against the extrapolated time reference has log–log slope `0.999995` over `q=0.015625–0.0625` and `0.99746` over `q=0.25–64`, establishing first-order time behavior on this fixed grid. The successive-step differences give the same interpretation; the `q=0.25` successive entry crosses a factor-four q gap and is excluded from any factor-two slope. The analytic-point error decreases monotonically in this measured range but approaches a `5.7647e-6` floor against the extrapolated field. Against an analytic *cell average*, the corresponding floor is `1.0853e-5`. These floors differ because the PGen initializes **point** values at cell centers. The analytic point–cell-average difference at final time is `5.70e-6`; it cannot be called a time-integration error. No small-q error increase is observed here. The q=64 run is stable but has `2.1810e-3` point-reference error, versus `6.3051e-6` at q=0.015625.

All twelve runs reached the common final time and positive finite radiation energy. The finest run's HDF time differs from the nominal T by `8.26e-15` code units (`1.06e-12` relative) after 81,920 floating-point time accumulations; the analyzer allows `2e-12` relative for this rounding while still checking the exact per-step dt log. Newton took 2–3 iterations per step; the maximum final nonlinear max norm was `6.01e-12` versus `1e-11`. Every recorded true FGMRES residual was below its `1e-10` target; the maximum across the twelve runs was `9.99e-11`. No relaxed/inexact acceptance, breakdown or backup event appears in the new fine-run logs. The domain-integrated radiation sum decreases because analytic Dirichlet boundaries permit outflow; a direct boundary-flux ledger was not instrumented, so the raw decrease is not a closed-domain conservation test.

All three finer cases in XD job 359833 use the same binary SHA-256 `3d35f222a4074024211e5eb57990688aee700745edd5c9c057f0ded4fa7602f4` as the original nine-point sweep. The complete source/input/job/module/log/HDF receipt is `/home/kosuke/simulation/wor221_226_runs_20261209/wor222_fine_ref_job359833` and compressed archive `/home/kosuke/simulation/wor222_fine_ref_job359833.tar.gz`, SHA-256 `18a55289ef6d01b7368dac2668b734d852fe0115e53d9f67f419cdf3ab3b9428`. The old nine-point raw receipts remain under jobs 359771 and 359820; the 12-point local manifest uses symlinks to those immutable directories and the new job. `wor222_analyze.py`, `wor222_all12_results/` CSV/JSON/PDF/PNG and `manifest_extended.csv` reproduce the result. The original nine-point CSV/figure are retained separately, with their finite `q=0.25` reference explicitly distinguished from the new extrapolated reference. The launch wall times in CSV include startup/output and are **not** a performance comparison.

## Application diffusion-number proxy

The accepted c22540 collapse snapshot (WOR-220) has 4,179,456 active cells. Using its actual HST step duration and the accepted Rosseland-opacity table, `wor222_collapse_diffusion_proxy.py` evaluates the **optically thick cell-centered proxy** `q₀=cΔt/(3ρκ_RΔx²)` rather than an inferred face coefficient. The distribution is median `1.888`, p90 `14.79`, p95 `32.80`, p99 `60.86`, maximum `117.45`. It varies strongly with AMR level (level 1 median `35.7`; level 21 median `2.06e-8`). The output CSV gives all level-wise counts and percentiles. At identical local opacity and spacing, `λ≤1/3` would make this an upper bound, but face averaging and lagged coefficients prevent a strict cell-to-face bound from this snapshot. This distribution must not be presented as actual solver face diffusion numbers. The snapshot's HDF time is float32 rounded, so the exact accepted cycle-22540 dt was taken from the matching history row and trajectory receipt. The opacity table SHA-256 is `d92fc783ad12b89fa602fbbcb1e86243e63a2a728f661e39535fa633705da377`. Collapse used a separate opt-in HLLE application lineage, not the fixed publication solver binary. Convection is deliberately excluded here per the user's scope instruction.

Suggested caption: *Relative L1 error of the one-dimensional Gaussian radiation-diffusion profile at fixed Nx=512 and final physical time. The left panel distinguishes the analytic point profile from its cell average; the numerical initial condition samples point values. The right panel compares each numerical solution with a same-grid first-order Richardson-extrapolated zero-timestep reference and with the next finer timestep. The numerical-reference difference scales linearly with timestep while the analytic comparison approaches a spatial/reference-definition floor.*

Suggested Discussion text: *Implicit FLD remains stable at diffusion number q=64 in this test, but its Gaussian-profile error is 2.18×10⁻³, compared with 6.31×10⁻⁶ at q=0.015625. Against a same-grid extrapolated time reference, the error scales nearly linearly with dt. The analytic error approaches a floor set by spatial discretization and the point-sampled initial condition. Local diffusion numbers in applications can be broad and must be interpreted alongside physical timescales and the face-dependent FLD limiter.*

Adoption: the common-time time-step figure and qualified collapse proxy are paper candidates. Retain the existing Figure 3 adoption until the author reviews the extended q-range, axis definition and possible replacement; no automatic paper value change.
