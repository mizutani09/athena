# WOR-228: Gaussian diffusion Figure 2 completion

## Scope and provenance

The five missing Gaussian diffusion calculations completed on XD2000 using
the **fixed publication source**, commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`. The same previously
validated WOR-222 binary was reused, SHA-256
`3d35f222a4074024211e5eb57990688aee700745edd5c9c057f0ded4fa7602f4`.
Its build used oneAPI `-O3`, MPI and double HDF5. The new cases ran on P-debug:
job **360760** (`q=0.125`, 5:46, exit 0) and job **360761** (four spatial
resolutions, 0:26, exit 0). Both were one-node shared jobs; the full Slurm
job records, module list, scripts and launcher resource reports accompany the
raw results. No production source, default, old numerical result or TeX was
modified.

The original Gaussian PGen, initial point-sampled profile, analytic x
ghost-cell boundary, fixed `lambda=1/3`, `hydro/active=fixed`, solver
tolerances and physical final time are identical to WOR-222. The latter is
`T=0.00781790848120669` code units. The diffusion number is

`q = D₀ Δt/Δx²`, `D₀ = c/(3ρ κ_R)`.

At fixed `q=0.5`, the chosen step counts are exactly `10, 40, 160, 640,
2560` for `Nx=32,64,128,256,512`. The `Nx=512` endpoint is the **existing**
WOR-222 job 359771 result. The new `Nx=512, q=0.125` case used exactly
10,240 steps. No shortened final step was necessary. Regenerating the old
`Nx=512, q=0.5` input with the copied WOR-222 generator produced its exact
old SHA-256
`30ba5bcd0f3ca5a72b5312d28286056ce8fc5796377f81f99edaa36f08f8d5a6`.

## Fixed-q combined space–time refinement

Every case had the requested constant timestep in the accepted Newton log;
no hydro CFL cap shortened it. The HDF final times agree with the common
target within the audited floating-point tolerance. The table reports the
relative L1 error against both the analytic **point** profile and analytic
**cell average** at the final time. The PGen initializes analytic point
values at cell centers.

| Nx | Steps | Measured q | Point relative L1 | Cell-average relative L1 | Point pairwise order |
|--:|--:|--:|--:|--:|--:|
| 32 | 10 | 0.5 | 5.76177e-3 | 6.90527e-3 | — |
| 64 | 40 | 0.5 | 1.46761e-3 | 1.75125e-3 | 1.9730 |
| 128 | 160 | 0.5 | 3.68645e-4 | 4.39100e-4 | 1.9932 |
| 256 | 640 | 0.5 | 9.22472e-5 | 1.09833e-4 | 1.9987 |
| 512 (WOR-222) | 2560 | 0.5 | 2.30553e-5 | 2.74626e-5 | 2.0004 |

Across all five points, the log–log fitted order is **1.9922** against point
values and **1.9943** against cell averages. Since keeping `q` fixed entails
`Δt ∝ Δx²`, this is a **combined space–time refinement** result. It does not
independently establish second-order *spatial* accuracy. The distinction
between point and cell-average references is visible already at `Nx=32`:
their relative L1 difference is `1.461e-3`; at `Nx=512` it is `5.702e-6`.

## Missing fixed-grid temporal point

The new `Nx=512, q=0.125` run fills the only factor-two gap between
`q=0.0625` and `q=0.25` in the existing WOR-222 time sweep. Its analytic
point relative L1 error is **1.00878e-5**, and its analytic cell-average
relative L1 error is **1.48495e-5**. The same-grid Richardson time reference
is the unchanged WOR-222 construction
`u₀ ≈ 2u(q=0.015625) − u(q=0.03125)`.

| q | Steps | L1 versus same-grid time reference | L1 versus next finer dt |
|--:|--:|--:|--:|
| 0.0625 (WOR-222) | 20480 | 2.16159e-6 | 1.08079e-6 |
| **0.125 (new)** | **10240** | **4.32310e-6** | **2.16152e-6** |
| 0.25 (WOR-222) | 5120 | 8.64591e-6 | 4.32281e-6 |

The fitted temporal slope over `q=0.015625–0.25` is **0.99998** against
the same-grid reference; the new adjacent ratios are also essentially two.
The analytic-point curve approaches the previously documented spatial and
initial-sampling floor as `q→0`. This time-reference result is not an
independent proof of the exact spatial solution.

## Numerical audit

- All five new cases reached the common time and saved finite, positive
  double-precision HDF5 radiation fields. For `q=0.125`, the minimum final
  radiation energy was `2208.276` in the existing analysis units.
- Every accepted Newton status was `converged`; there were no backup/retry,
  relaxed linear acceptance, breakdown or fatal events. New runs required at
  most two Newton iterations per step. The largest new final nonlinear max
  norm was `6.53e-15`, below the `1e-11` threshold. The largest recorded true
  FGMRES relative residual was `9.99783e-11`, below its `1e-10` target.
- The largest Slurm step MaxRSS was about 1.29 GiB for job 360760 and
  1.16 GiB for job 360761. These are Slurm step measurements, not a claim
  about total allocated-node peak memory.
- Analytic Dirichlet x boundaries permit net radiation outflow. The change
  in domain-integrated radiation energy is therefore not a closed-box
  conservation failure. No separate boundary-flux ledger was instrumented.

## Files and handoff

- Candidate Figure: `figures/wor228_gaussian_figure2_candidate.pdf` (and PNG).
  Paper-style labels/ticks/lines/markers follow the existing Figure style.
  The left panel shows the fixed-q combined refinement; the right panel
  shows the now complete thirteen-point `Nx=512` time sweep.
- Data: `results_spatial/spatial_metrics.csv`, `spatial_profiles.csv`,
  `spatial_summary.json`; `results_temporal13/wor222_error_metrics.csv`,
  `wor222_profiles.csv`, `wor222_richardson_reference.json`, and
  `merged_manifest.csv`.
- Regeneration: `make_inputs.py`, `wor222_make_input.py`,
  `prepare_temporal_manifest.py`, `wor222_analyze.py`, `analyze_spatial.py`,
  `plot_figure2_candidate.py`. Exact commands and source paths are in
  `README.md`. New input SHA-256 values are in `inputs/manifest.csv`.
- Local raw jobs:
  `/home/kosuke/simulation/wor228_gaussian_runs_20261209/q0125_job360760/`
  and `.../spatial_q05_job360761/`. XD raw jobs:
  `/work/mizutaniks/wor228_gaussian_20261209/output/`. Both raw packages
  are in `dropbox:raw_packages/wor228_gaussian_20261209/`, with readback
  SHA-256 verified: q job
  `34d7bc9c5d53cbfbe6582535178f85b7d26eabf5f0f516163e35ae91b85d4eb1`,
  spatial job
  `b486cad1a5c224f447b79ee051bb5a57b146d5456b5da5bbaeeca18c3ea10268`.
  The small analysis package, including the candidate PDF and CSV files,
  is mirrored at `dropbox:raw_packages/wor228_gaussian_20261209/analysis/`;
  a checksum check found 28 matching files and zero differences.
  The original twelve WOR-222 cases remain under jobs 359771, 359820 and
  359833; the new thirteen-case analysis uses symlinks to those immutable
  directories rather than duplicating or overwriting them.

Suggested caption: *Gaussian radiation diffusion at a common physical time.
Left: relative L1 errors for a fixed diffusion number `q=D₀Δt/Δx²=0.5`
while the cell width and timestep are refined together; both analytic point
and cell-average references are shown. Right: `Nx=512` timestep sweep,
including the new `q=0.125` calculation, against the analytic point profile,
the same-grid Richardson time reference and successive timestep solutions.
The different references separate temporal behavior from the small-timestep
spatial/initial-sampling floor.*

Suggested Section text: *At fixed `q=0.5`, coupled space–time refinement from
32 to 512 x cells gives an approximately second-order decrease in the
Gaussian-profile L1 error. At fixed 512-cell resolution, the added `q=0.125`
point closes the factor-two timestep sequence and supports first-order
temporal convergence relative to a same-grid extrapolated reference. The
continuum point and cell-average comparisons retain the effects of spatial
discretization and point-sampled initial conditions.*

**Adoption:** the new PDF and CSV are paper candidates. The WOR-228 issue
calls this Figure 2, whereas earlier WOR-222 materials refer to Figure 3;
the paper editor should reconcile figure numbering. Retain the currently
adopted Figure and TeX until author review.
