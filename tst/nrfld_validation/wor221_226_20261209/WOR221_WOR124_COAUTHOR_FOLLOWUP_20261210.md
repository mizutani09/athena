# WOR-221 / WOR-124: convergence follow-up after coauthor discussion

## Provenance and definitions

The uniform/fixed-AMR Gaussian tests use publication source commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`. All instrumentation is
applied only to disposable build copies; the branch contains scripts, inputs,
CSV, and figures, but no production `src` edits. The first frozen Schur system
`S δE=b` is compared at identical post-explicit state. The plotted physical
radiation field is the frozen radiation field plus the partial correction,
`E_k=E_base+δE_k`. The Gaussian tests have a single Newton correction. The
strict discrete reference is an independent no-PC solve with native true
residual `8.1e-15` to `9.7e-14`, checked against an independent discrete Fourier
solution on uniform grids to relative RMS `≤1.7e-13`.

The native true residual is the unweighted Euclidean norm
`||b-SδE_k||_2/||b||_2` over the Schur vector; this is the stopping norm.
The field-error norm is `sqrt(Σ_leaf V_i(E_k-E_ref)_i²)` divided by
`sqrt(Σ_leaf V_i(E_BE,analytic-1)_i²)`. Its spatial floor is the same normalized
norm of the strict discrete field minus the cell-averaged analytic backward-Euler
field. Thus the iteration rate below is **not** a spatial convergence order.

## 1. Mean convergence rates of the 12 existing histories

For iterations 0 through the final accepted first-Schur iteration `K`, the
geometric residual factor is `(r_K/r_0)^(1/K)`; the corresponding mean slope is
`log10(r_K/r_0)/K`. Here `r_0=1`. The iterative-error factor uses the same
formula with error to the strict discrete field; the CSV also gives a factor
stopped at relative error `1e-8`, before the strict-reference/roundoff floor.
The final column is the first iteration at native true residual `≤1e-10`.

| Mesh | Finest Nx | PC | Residual factor/iter | Mean log10 slope | Discrete-error factor/iter | Error < BE spatial floor | Native target |
|---|---:|---|---:|---:|---:|---:|---:|
| Uniform | 64 | none | 0.401 | -0.396 | 0.389 | 13 | 26 |
| Uniform | 64 | MG | 0.032 | -1.501 | 0.029 | 2 | 7 |
| Uniform | 128 | none | 0.725 | -0.140 | 0.724 | 6 | 72 |
| Uniform | 128 | MG | 0.031 | -1.511 | 0.028 | 2 | 7 |
| Uniform | 256 | none | 0.640 | -0.194 | 0.636 | 4 | 52 |
| Uniform | 256 | MG | 0.020 | -1.688 | 0.018 | 2 | 6 |
| Fixed AMR | 64 | none | 0.762 | -0.118 | 0.765 | 20 | 85 |
| Fixed AMR | 64 | MG | 0.081 | -1.089 | 0.078 | 2 | 10 |
| Fixed AMR | 128 | none | 0.783 | -0.106 | 0.785 | 19 | 95 |
| Fixed AMR | 128 | MG | 0.077 | -1.111 | 0.075 | 2 | 10 |
| Fixed AMR | 256 | none | 0.777 | -0.109 | 0.776 | 17 | 92 |
| Fixed AMR | 256 | MG | 0.075 | -1.127 | 0.070 | 2 | 9 |

These rates average over the **whole trajectory** and should not be read as
constant asymptotic rates. In particular the uniform Nx=64 no-PC curve changes
rapidly around iterations 13–20. Its native log10 residual slopes are -0.106
for iterations 10–13, -0.457 for 13–16, and -0.663 for 16–20; corresponding
Nx=128 slopes are -0.148, -0.115, and -0.094. No restart occurs before 20.
An independent common-residual-interval check interpolates the first crossings
of `10^-2` and `10^-8` in log residual. Its geometric factors for uniform
no-PC Nx=64/128/256 are `0.380/0.750/0.645`; for fixed-AMR no-PC they are
`0.774/0.795/0.794`. MG-preconditioned factors over that interval are
`0.030/0.029/0.019` (uniform) and `0.079/0.086/0.075` (AMR). The fractional
crossing iterations and slopes are in `average_convergence_rates.csv`.
The low Fourier modes (especially mode 1) dominate the Nx=64 error through
iteration 13, whereas after iteration 16 higher modes dominate; Nx=128 retains
substantial modes 1–4 through iteration 20. This is consistent with the
Krylov polynomial suppressing the populated low modes earlier at Nx=64, but
does not uniquely establish a general multigrid-like mechanism. The MG-PC
curves are fast at all resolutions. The end points of the iterative-error
factor can be influenced by the strict-solve and floating-point floors; use
`discrete_error_safe_geometric_factor` in the CSV for floor-insensitive fits.

## 2. Diagnostic fixed-Schur MG and production standalone MG

The diagnostic iteration is `u_(k+1)=u_k+MG(b-Su_k)`, with the **same** Schur
operator, RHS, initial zero correction, mesh, and preconditioner as FGMRES+MG.
It records a true residual after every V-cycle. An unconverged diagnostic run
aborts; it cannot accept a physical step. The 12 diagnostic and production
standalone-MG Gaussian runs all converged without exceptional acceptance.

| Mesh | Nx | Fixed-Schur MG cycles | First production MG solve cycles | Production total cycles | Production Newton corrections |
|---|---:|---:|---:|---:|---:|
| Uniform | 64 | 9 | 9 | 9 | 1 |
| Uniform | 128 | 8 | 8 | 8 | 1 |
| Uniform | 256 | 7 | 7 | 7 | 1 |
| Fixed AMR | 64 | 15 | 10 | 60 | 6 |
| Fixed AMR | 128 | 14 | 9 | 59 | 6 |
| Fixed AMR | 256 | 13 | 9 | 49 | 5 |

The diagnostic fixed-Schur MG achieved native true residual below `1e-10` in
all six cases. On uniform grids the production standalone-MG first-solve
defect and cycles nearly match the fixed-Schur MG iteration. On AMR the
production solver's own defect acts on a different MG/Newton correction path,
so its values cannot be placed on the fixed-Schur true-residual axis. Its
shorter first solve is offset by 5–6 Newton corrections; the accepted field
still agrees with the independent strict field to `≤6.5e-12` in the stated
contrast-normalized norm. The production curve is plotted separately.
The diagnostic iteration applies the fixed Schur operator once per reported
cycle to form its residual, yielding 7–15 explicit operator applications and
the same number of one-V-cycle MG corrections across these Gaussian cases.
Production standalone MG uses its own multilevel stencil work; its cycle
count is not an equivalent Schur matrix-vector count. The exact counters are
in `mg_comparison_summary.csv`.

Five independent local single-rank launches per mesh/method used a timing
binary without per-iteration field probes. Direct first-solve clock readings
and complete process wall times are separate columns in
`mg_timing_summary.csv`; the latter includes startup and output. For fixed-AMR
Nx=128, median direct first-solve seconds are 0.1035 (no PC), 0.0417
(FGMRES+MG), 0.0503 (diagnostic MG), and 0.0276 (production MG). The median
complete process time is 0.576, 0.534, 0.524, and 0.916 s respectively; the
production path costs more in total because of its six Newton corrections.
The table records min/max launch range and peak process RSS. One FGMRES
iteration, one MG V-cycle, and one production MG cycle have different costs.

## 3. Spatial and Fourier distribution

The new uniform Nx=64 and 128 figures and CSV cover iterations
0, 1, 2, 5, 10, 13, 16, 20. Every comparison is at the **same physical cell
centers and cell averages**. The spatial CSV includes signed error to the
strict discrete field, signed error to the analytic BE field, signed true
Schur residual, and the strict-discrete minus analytic-BE difference; absolute
values can be obtained directly. Both spatial and Fourier plots use the native
iterate, without spline interpolation. The Fourier CSV gives each mode's
absolute amplitude in the error and residual. The late Nx=64 tail is visible
in the spatial error and in the change from low to higher surviving modes;
this complements the earlier Ritz/Fourier report but does not prove a unique
causal explanation.

## 4. Gaussian width and timestep controls

All series use uniform periodic constant-coefficient diffusion, positive
cell-averaged Gaussian initial data, fixed limiter 1/3, and strict independent
reference solves. The source/PGen and acceptance rules are unchanged. Here
`q=D Δt/Δx²`; `w` is the Gaussian standard deviation in a unit box. A is the
existing physical-width/fixed-q series. B fixes `w/Δx` and `q` (therefore is
**not** a spatial-order test). C fixes physical `w=0.07` and the finest-grid
physical `Δt=0.003908954240603345` code units; its q rises with resolution.

| Series | Nx=64 (w,q; none/MG iters) | Nx=128 | Nx=256 |
|---|---|---|---|
| A | 0.070,16; 26/7 | 0.070,16; 72/7 | 0.070,16; 52/6 |
| B | 0.070,16; 26/7 | 0.035,16; 86/7 | 0.0175,16; 86/7 |
| C | 0.070,1; 14/6 | 0.070,4; 26/6 | 0.070,16; 52/6 |

All 18 B/C ordinary and strict-reference runs reached their intended
physical time, stayed positive, converged in one Newton correction, and met
native true residual `≤1e-10` without exceptional acceptance. An independent
output audit of these 18 runs plus the 12 standalone-MG comparison runs
passed 30/30 checks: `E_r>0`, `ρ>0`, matched final time, Newton convergence,
no over-target acceptance, and periodic mass unchanged at printed precision.
The largest `|Δ∫E_r dV|/∫E_r dV` was `4.80e-14`. Full per-run values are in
`control_run_audit.csv`; the production standalone-MG own defect is deliberately
not relabeled a native Schur residual. Fourier power
in modes 1–5 of the initial RHS is approximately 96.5% in A/C; in B it falls
from 96.7% to 29.3% to 1.9% as the narrowed Gaussian populates higher modes.
Thus Nx alone does not control the convergence shape. The fixed physical dt
in C was chosen as the finest A dt to stay within the integrator's timestep
cap on every mesh. Earlier exploratory C attempts requested a larger common
dt and were **excluded** because the integrator silently reduced the actual
dt on finer grids. The final C CSV uses the measured equal dt.

## 5. Second-core one-step comparison

The read-only archived checkpoint is cycle 22553 at
`t=1985.7342973730583` code units. The next step is
`Δt=2.8988604998756061e-7`, on 8163 active 8³-cell blocks and AMR levels
1–21. Its SHA-256 is
`320ea2f449f70e3489c505e3c8e94187596f55258c35c1d8129a76d8b57cd3fb`.
The actual collapse source is
`b669a8b3de8b77a8a6f9dc9b6bd4900d6a410eec`, with native FGMRES source
SHA-256 `3540c4d4a13b17bf77ceac9e9da121941a8bc570218bb8479d56c53989c7795b`.
It differs from the publication source in 55 `src` files; this comparison
does **not** establish publication-source equivalence for collapse. The EOS
and Rosseland/Planck tables are the archived Tomida extended nested EOS and
Semenov/OPTAB blend named in `wor221_collapse_one_step.sbatch`. The one-step
jobs used two XD M-test-a nodes, 128 MPI ranks, identical rank/block geometry,
`fgmres_restart=40`, at most 300 FGMRES iterations, two V-cycles per MG
preconditioner application, and the archived production time/opacity/AMR
settings. No long collapse was replayed and the checkpoint was not modified.
The EOS table SHA-256 is
`a76f1e2a9e1dba2b7f99e047c5ac4d36d36169bd6501985ca4eb5b757728c329`,
and the opacity table SHA-256 is
`d92fc783ad12b89fa602fbbcb1e86243e63a2a728f661e39535fa633705da377`.
The sparse-history, frozen-coefficient, and clock-only diagnostic binary
SHA-256 values are respectively
`d6fc30b1ec67ff9b486f8fe1099df8d2f0d2ee8d0983540238a01713919c0a9e`,
`054a4d79a4e23c7793c45b1156626bad2c1dbec47b00bc2d5c16ea129101b4e0`,
and `78ced8512939ca420f7158d3a8b431f4ee96e3e75509ba956d8ea7ae94c72024`.

The first post-explicit Schur system has an identical frozen physical base
field for all sampled 535,536 cells (`max |ΔE_base|=0`). A **separate**
FGMRES+MG solve at threshold `1e-12`, with the archived bounded-inexact cap
disabled, reached native true residual `1.529e-15` after two iterations;
its volume-weighted true residual was `1.492e-12`. It supplies the strict
discrete correction reference. This is a genuine independently converged
reference, not an iteration-cap endpoint. The ordinary first-system results
are:

| Solver on frozen first Schur system | Iterations / cycles | Native true residual | Volume-weighted true residual | Sampled volume RMS error to strict correction |
|---|---:|---:|---:|---:|
| FGMRES, identity PC | 88 | `1.821e-8` | `4.847e-7` | `4.983e-4` |
| FGMRES + MG | 1 | `1.235e-10` | `2.501e-10` | `6.289e-7` |
| Diagnostic fixed-Schur MG Richardson | 1 MG application (2 V-cycles) | `1.235e-10` | `2.501e-10` | `6.289e-7` |
| Independent strict FGMRES + MG | 2 | `1.529e-15` | `1.492e-12` | reference |

The sampled RMS correction magnitude of the strict solution is `23.812` in
code-energy units, so the ordinary no-PC and MG relative sampled errors are
`2.09e-5` and `2.64e-8`. The FGMRES+MG and diagnostic MG fields agree to
sampled precision after their first iteration/cycle. The native residual and
volume-weighted residual differ substantially on AMR: the many small fine
cells affect the native Euclidean norm differently from the physical-volume
norm. Hence a native residual below `2e-8` does not imply an equally small
volume-weighted *correction error*.
The archived diagnostic log calls its one preconditioner application
`mg_vcycles=1`; the input requests two V-cycles **per application**, so the
underlying count is two. The reproducer now prints both counters explicitly.
For the first system the algorithmic Schur matrix-vector counts were 90
(no PC, 88 Krylov iterations), 1 (ordinary FGMRES+MG), 1 (fixed-Schur MG),
and 3 (strict FGMRES+MG, two Krylov iterations). The latter three used 2,
2, and 4 underlying MG V-cycles, respectively. Extra operator applications
to sample the true residual and fields belong to the diagnostic binary and
are excluded from those counts and from the clock-only performance runs.

The error location changes over no-PC iterations. At iterations 1/20/40,
levels 20–21 account for 99.996%/99.9998%/99.91% of the sampled
volume-weighted squared error. By iterations 80/88, levels 11–12 account for
89.4%/90.3%; the refined core error has been suppressed while a broader
intermediate-level component persists. The central-plane map, level/radius
profiles, and signed sampled-cell CSV show this explicitly. The frozen Schur
face-diffusion number is measured from the six face coefficients, not inferred
from a new limiter evaluation. Its sampled 5th/50th/95th percentiles are
`5.88e-9 / 5.34e-4 / 2.48`; the optically thick opacity-table proxy is
`5.80e-9 / 5.25e-4 / 3.46`. At no-PC iteration 88, 87% of the sampled
volume-weighted squared error is in density `10^-12–10^-10 g cm^-3`, 82%
in gas temperature `10^3–10^3.5 K`, and 52.5% at frozen face diffusion
number `10^-4–10^-2`. These are correlated bins, not proof of one coefficient
causing the remaining error.

The **full Newton step** gives a different answer from the first Schur solve.
FGMRES+MG, diagnostic fixed-Schur MG, production standalone MG, and the strict
FGMRES+MG reference all converged in three outer Newton corrections and
reached cycle 22554 at the identical printed physical time
`1985.7342976629443`. The accepted history vectors differ from ordinary
FGMRES+MG by at most `8.41e-14` relative across these solvers, with positive
recorded `E_r,min=2.906e-10`, `ρ_min=2.470e-20`, and `P_min=1.198e-11` in
code units. Gas mass changed by `5.95e-12` relative from the archived history
row; this collapse model is not a closed conservation box, so that number is
not interpreted as a solver conservation defect. The no-PC run's **second**
Schur solve hit the common 300-iteration cap with native residual `6.385e-7`,
above both the `2e-8` target and the archived `1e-7` bounded-inexact cap;
the timestep was rejected. Its first-system convergence therefore must not
be presented as a successful no-PC physical update.

The archived bounded-inexact environment variable sets `inexact_accept=1`
whenever the residual is below its `1e-7` cap, even when it already lies
below the ordinary `2e-8` target. Thus the flag appears on some successful
MG-preconditioned summaries, but their independently checked true residuals
were **below the ordinary target**; no over-target acceptance was needed.
The no-PC second solve had `inexact_accept=0` and genuinely failed. The
production standalone-MG trace has a different own-defect normalization and
rediscretized coarse-grid path. It logged seven internal MG calls (131
V-cycles in total, 30 in its first call) during the converged three-Newton
step; these are not points on the frozen-Schur residual curve.

The physical one-step outputs and raw iteration fields remain on XD under
`/work/mizutaniks/wor221_124_collab_20261210/`. Primary Slurm job IDs are
361461 (FGMRES+MG), 361462 (fixed-Schur MG), 361463 (no PC), 361464 (strict
reference), 361450 (production MG), and 361470 (frozen coefficient probe).
Each job directory contains source/binary/table hashes, log, resources, and
status; all except the earliest production-MG job also contain an exact input
overlay. The raw first-Schur fields are sampled
at selected iterations; the summary CSV, central-plane signed samples, and
plots are in `wor221_restart_analysis/collapse_*`. The source/provenance and
table SHA values are in each XD `provenance.txt`. The diagnostic binary
includes extra true-residual matvecs, reductions, and CSV I/O, so its elapsed
time is **excluded** from the performance comparison below.

### Clock-only first-solve performance

Clock-only repeat launches use a separate binary with only the native solver
clock calls; no per-iteration field probes, additional operator products,
reductions, or CSV output enter the measurements. The first direct FGMRES
clock covers the native linear solve, whereas the standalone production MG
clock covers only `SchurMultigridBackend::SolveMG`; its backend setup and
later Newton updates are outside this timer. Therefore, the direct timings
have different scopes and should not be interpreted as a speed ranking.
Complete-process wall time includes restart reading, outer updates, and
output. The Slurm `MaxRSS` is a job-step metric, not a per-rank peak or an
estimate of the full 128-rank aggregate. Per-launch values, ranges, binary
hashes, and statuses are in `collapse_clock_launches.csv`; the median and
range reduction is in `collapse_clock_summary.csv`.

The matched-node cohorts each used `cna085–086`, 128 ranks, three independent
launches, the same checkpoint, and the same two-V-cycle setting. Numbers below
are median seconds or GiB, with the observed launch range in parentheses.

| Solver | Accepted launches | First direct solve (s) | Sum of direct solves (s) | Complete process (s) | Slurm-step MaxRSS (GiB) |
|---|---:|---:|---:|---:|---:|
| FGMRES+MG | 3/3 | 0.4808 (0.4753–0.4821) | 1.6608 (1.6548–1.6854) | 120.76 (92.26–121.13) | 37.98 (37.97–37.99) |
| Production standalone MG | 3/3 | 0.0919 (0.0853–0.0933) | 0.9003 (0.8682–0.9655) | 122.43 (118.96–131.18) | 39.09 (36.64–39.82) |
| FGMRES, no PC | 0/1 | 8.6405 | 37.1551 | 60.63 to **failure** | 30.79 |

The process-wall ranges overlap, so these launches do not establish a
reliable time-to-solution ordering between FGMRES+MG and production MG.
An additional three FGMRES+MG launches on `cna143–144` had nearly the same
first direct solve median (`0.4802` s) but a wider complete-process range
(`110.62–143.83` s) and different step `MaxRSS` (`40.49–41.23` GiB), further
illustrating why startup/I/O and job-step memory should not be ascribed to
the first Schur solver. The no-PC process time ends at a rejected timestep;
it is not a successful time-to-solution measurement.

## Figure recommendation

The existing six-panel Figure 10 candidate remains the main paper figure.
`wor221_convergence_six_panel_with_diagnostic_mg.pdf` is an updated variant
that adds fixed-Schur MG cycles on the same three metrics. Its x-axis mixes
FGMRES iterations and MG cycles, which have unequal cost; the timing table
should accompany it if chosen. Production standalone MG is deliberately
absent from that common-operator figure and plotted separately.
Add the geometric-factor table (or selected values) in Section 4.1, and state
that the native true residual and volume-weighted field-error norms differ.
The fixed-Schur MG comparison, spatial/Fourier panels, width/dt controls, and
collapse case are diagnostic supplementary figures unless the authors choose
to expand Section 4.1. A compact caption can say: “Error relative to the
cell-averaged backward-Euler Gaussian solution, error relative to an
independently converged discrete solution, and true Schur residual versus
FGMRES iteration for uniform and fixed-AMR grids. Field errors use active
leaf volumes and are normalized by the analytic perturbation contrast;
residuals use the same volume weighting in the figure. Lines connect actual
iterations. The discrete-reference solves reached native true residual below
`1e-13`; the ordinary histories stop at native `1e-10`. The analytic-error
plateau therefore measures discretization, while the remaining descending
curve measures unfinished linear iteration.”

## Reproduction index

- Main histories and strict references: [WOR221_restart_history_20261210.md](WOR221_restart_history_20261210.md), `wor221_restart_analysis/convergence_history.csv`.
- Mean rates: `wor221_average_rates.py`, `wor221_restart_analysis/average_convergence_rates.csv`.
- Same-operator MG: `wor221_instrument_mg_richardson.py`, `wor221_run_mg_matrix.py`, `wor221_analyze_mg_matrix.py`, `wor221_restart_analysis/mg_fixed_schur_*`.
- Production MG: `wor221_instrument_production_mg.py`, `wor221_restart_analysis/mg_production_own_defect.*`.
- Wall times and RSS: `wor221_time_mg_matrix.py`, `wor221_reduce_mg_timing.py`, `wor221_restart_analysis/mg_timing_summary.csv`.
- Spatial/Fourier: `wor221_spatial_fourier_diagnostic.py`, `wor221_restart_analysis/uniform_n{64,128}_{spatial,fourier}.*`.
- Width/dt: `wor221_make_width_dt_controls.py`, `wor221_analyze_width_dt.py`, `wor221_width_dt_inputs/`, `wor221_restart_analysis/width_dt_*`.
- Output and conservation checks: `wor221_audit_controls.py`, `wor221_restart_analysis/control_run_audit.csv`.
- Collapse: `wor221_instrument_collapse_sparse.py`, `wor221_instrument_collapse_coeff.py`, `wor221_collapse_one_step.sbatch`, `wor221_analyze_collapse_one_step.py`, `wor221_collapse_midplane_map.py`, and `wor221_restart_analysis/collapse_*`; raw XD job directories are listed above.
- Collapse timing and provenance: `wor221_reduce_collapse_timing.py`, `wor221_collapse_manifest.py`, `wor221_restart_analysis/collapse_clock_{launches,summary}.csv`, `collapse_sacct.csv`, and `collapse_run_manifest.csv`. The manifest gives per-job input/log/provenance SHA-256 and raw XD directory; the earliest production-MG diagnostic job had no separate input overlay, so that entry has an empty input hash and is reproduced with `wor221_collapse_one_step.sbatch` plus the archived restart settings.
- Cellwise true-residual follow-up: [WOR221_COLLAPSE_RELATIVE_RESIDUAL_20261210.md](WOR221_COLLAPSE_RELATIVE_RESIDUAL_20261210.md), `wor221_instrument_collapse_residual.py`, `wor221_plot_collapse_relative_residual.py`, and `wor221_restart_analysis/collapse_relative_residual_*`.

No paper TeX, publication solver, or default was modified.
