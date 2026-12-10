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

All 18 ordinary B/C solves and strict references reached their intended
physical time, stayed positive, converged in one Newton correction, and met
native true residual `≤1e-10` without exceptional acceptance. Fourier power
in modes 1–5 of the initial RHS is approximately 96.5% in A/C; in B it falls
from 96.7% to 29.3% to 1.9% as the narrowed Gaussian populates higher modes.
Thus Nx alone does not control the convergence shape. The fixed physical dt
in C was chosen as the finest A dt to stay within the integrator's timestep
cap on every mesh. Earlier exploratory C attempts requested a larger common
dt and were **excluded** because the integrator silently reduced the actual
dt on finer grids. The final C CSV uses the measured equal dt.

## 5. Second-core one-step comparison

Pending XD analysis. The archived near-second-core checkpoint is cycle 22553
at `t=1985.7342973730583`, with next `dt=2.8988604998756061e-7` in the
pilot. It is read-only. Actual collapse source commit
`b669a8b3de8b77a8a6f9dc9b6bd4900d6a410eec` differs from the publication
source above. One uninstrumented-equivalent pilot at the archived state
completed cycle 22554 on 128 XD ranks with FGMRES+MG, without replaying the
long collapse. The current diagnostic jobs test the first fixed Schur system
and a full one-step acceptance separately. The output will distinguish native
linear true residual, production MG's own defect, and outer Newton convergence.

## Figure recommendation

The existing six-panel Figure 10 candidate remains the main paper figure.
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
- Collapse: `wor221_instrument_collapse_sparse.py`, `wor221_collapse_one_step.sbatch`; raw XD job directories and completed provenance to be added after analysis.

No paper TeX, publication solver, or default was modified.
