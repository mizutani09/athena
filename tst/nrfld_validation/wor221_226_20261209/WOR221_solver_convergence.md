# WOR-221: native linear solver and MG convergence audit

Status: controlled uniform and fixed-AMR pilots complete; production defaults unchanged. The uniform FGMRES correction history is a candidate supplemental performance figure. The direct-MG path needs a separate operator-level history before it can be placed on that same linear-iteration axis.

## Provenance and methods

The diagnostic split follows [Tomida & Stone (2023), Figures 5, 7 and 8](https://arxiv.org/pdf/2302.13903): they plot analytic error, error to a fully converged discrete solution and defect separately, and show that coarse–fine interfaces can control late-stage AMR convergence. Their equation is a self-gravity Poisson solve; the rates and FMG-versus-MGI costs cannot be transferred numerically to the FLD Schur operator. Here the true residual and correction error are computed for the *same frozen FLD linear system* wherever a direct comparison is claimed.

The base source is publication commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`. The AMR build overlays only the verification PGen `wor221_nrfld_diff_amr_interface.cpp`; solver source and defaults are unmodified. Each XD receipt saves build flags, binary SHA-256, input SHA-256, Slurm placement and logs in `/home/kosuke/simulation/wor221_226_runs_20261209/`. The history and preconditioner-linearity probes use *separate diagnostic binaries*; their instrumentation is excluded from the five-repeat timing table. All runs are 8 MPI ranks, Intel oneAPI, `-O3`, double-precision solver and native Newton/Schur system. The uninstrumented uniform timing binary writes float32 HDF; double-HDF diagnostic reruns verified field agreement. The AMR binary writes double HDF.

The uniform test is one implicit step of radiation-only Gaussian diffusion on 64×8×8 Cartesian periodic cells, 8³ cubic MeshBlocks, `D₀Δt/Δx²=16`, identical initial field and tolerances. The first frozen Schur system is the comparable linear system for the two FGMRES variants. A strict `10⁻¹²` FGMRES+MG correction is the discrete reference; the physical Gaussian analytic solution is a different reference. The history diagnostic computes true residual and correction error at every iteration, adding matrix-vector applications and output I/O. The uninstrumented timings do not include those probes.

The fixed-AMR pilot uses the WOR-216 smooth cosine PGen: root 64×8×8, one refined slab `0.25≤x≤0.75`, 36 cubic 8³ leaf MeshBlocks, one step `Δt=0.0006`. The initial field is the exact cell average of `1+0.05 cos(2πx)`, uniform opacity 4, fixed limiter `1/3`. The analytic comparison is the same cell average multiplied by the backward-Euler continuum decay `(1+μΔt)⁻¹`; thus the quoted error isolates the spatial discretization under this one-step time formula. The reference numerical field is the FGMRES-no-PC solution. `wor221_analyze_amr.py` reads all leaf cells and volume weights.

## Uniform FGMRES correction and performance

| Solver | First FGMRES iterations | True relative linear residual | First-solve A applications | First-solve MG V-cycles | Five-run median all-step wall [range], s | Slurm step MaxRSS median, MiB |
|:--|--:|--:|--:|--:|--:|--:|
| FGMRES, no PC | 90 | 7.90e-11 | 95 | 0 | 0.02321 [0.02298, 0.02553] | 1109.8 |
| FGMRES + MG | 8 | 2.46e-11 | 9 | 8 | 0.02133 [0.02068, 0.02176] | 1112.4 |
| Standalone MG | n/a | n/a on common frozen Schur axis | not measured | 264 total across 33 Newton corrections | 0.18499 [0.18457, 0.18919] | 1116.2 |

The strict discrete reference required 10 FGMRES iterations, 11 A applications and 10 MG V-cycles; true residual was `2.16e-13`. Both FGMRES variants reached the same final Gaussian analytic relative L1 error of about `0.0259833`. That physical error is much larger than their linear-solve differences at `q=16`. The direct-MG run converged with final nonlinear max residual `4.90e-12`; its 264 V-cycles were counted using `show_defect=true`, which itself adds diagnostic work. The MG row is not a first-solve count. All three methods had positive final radiation energy and no recorded relaxed/inexact acceptance.

MG preconditioning reduced FGMRES iterations by 11.25× in this test, but the median all-step wall improved by only about 8.1%; a V-cycle costs far more than an A application on this small distributed mesh. These wall figures include the three Newton corrections but exclude initialization, HDF I/O and history instrumentation through the in-code rank timer. `MaxRSS` is Slurm's maximum for the MPI step, not an exact per-rank distribution. These five paired runs measure this small problem; they are not a claim about the paper's large-grid weak scaling.

## Fixed-AMR check

| Solver | FGMRES iterations | True relative linear residual | Newton iterations | Final nonlinear max | Absolute volume-weighted analytic L1 | Relative L1 vs no-PC discrete field |
|:--|--:|--:|--:|--:|--:|--:|
| FGMRES, no PC | 15 | 3.43e-11 | 1 | 1.59e-16 | 3.68057e-8 | reference |
| FGMRES + MG | 7 | 3.69e-11 | 1 | 4.31e-16 | 3.68057e-8 | 1.39e-17 |
| Standalone MG | n/a | n/a | 2 | 2.74e-14 | 3.68057e-8 | 1.74e-15 |

All three methods had the same leaf topology, physical time, positive `E_r≥0.95009`, and converged nonlinear residual. Figure `wor221_amr_spatial_error.pdf` plots the analytic error and the two coarse–fine planes. The original one-step AMR run is too short for meaningful solver wall comparison: `/usr/bin/time` includes MPI startup and file output. A later ten-step, output-free rank-timer comparison on the same fixed AMR grid is reported below. The existing WOR-216 multi-resolution test supplies spatial order and common-face conservation; this pilot compares solvers on one fixed AMR grid.

### Supplemental fixed-AMR wall comparison, job 359883

The already verified, uninstrumented AMR binary (`df6b11cee5f2c355efe62a0aab56409d17d32c991fe95607afc8851480543324`) was reused with the same source/PGen/initial input. `wor221_xd_amr_timed_repeats.sbatch` ran five paired independent processes of each solver on one shared XD M-debug node with eight MPI ranks, 36 leaf blocks and 18,432 active cells. Each process took one warm-up plus ten measured steps; output cadence was suppressed during timing. The three methods reached the identical final physical time `0.006656690126293996`. The in-code rank timer excludes startup and output. All 15 runs converged at Newton maximum residual ≤`2.98e-14`; the FGMRES runs met every logged true linear target of `10⁻¹⁰`, with no recorded backup events.

| Solver | Median measured wall s/step [five-run range] | Median implicit s/step | FGMRES iterations in all 11 physical steps | Ratio to no-PC wall |
|:--|--:|--:|--:|--:|
| FGMRES, no PC | 0.092676 [0.092519, 0.092731] | 0.085421 | 137 | 1.000 |
| FGMRES + MG | 0.114328 [0.114133, 0.114533] | 0.107088 | 77 | 1.234 |
| Standalone MG | 0.176696 [0.176519, 0.177231] | 0.169545 | n/a | 1.907 |

Here the MG preconditioner cuts Krylov iterations but is **23.4% slower** in complete-step wall time on this tiny fixed-AMR mesh. This is the measured result, not a recommendation to change the production solver: larger meshes can amortize the V-cycle differently. Repeats are independent processes but share a single allocated node, so they do not measure node-to-node variability. The total FGMRES counts include the warm-up while wall times exclude it. Full-field equality after eleven steps was not checked because output was suppressed; the one-step fixed-AMR field comparison above remains the numerical consistency check. Per-run CSV and summary are in `wor221_amr_timing_results/`, reducer in `wor221_analyze_amr_timing.py`, complete Slurm/input/log/rank-JSON receipts in `/home/kosuke/simulation/wor221_226_runs_20261209/wor221_amr_timing_job359883` and XD counterpart. A compressed raw-receipt checkpoint is in Dropbox `AstroResearch/FLD_Paper_WOR213_Review_20261209/raw_packages/wor221_226_raw_receipts_20261209_1520JST.tar.gz`, SHA-256 `a6e686e4a4522c6a318eb2d1817264fba6dda48317efc7150c73730f55b88080`; the downloaded copy was hash-checked. Earlier job 359882 failed before any physical step because its timing script passed a missing input key as a command-line override; this was corrected by adding the key to each copied input. It contributes no performance data.

### Limiter-active variable-coefficient AMR Schur control

The optional harder-system control reuses the same fixed solver and verification PGen binary. The 36-block fixed-AMR mesh has a smooth tenfold density/opacity slab and a transverse radiation perturbation. The limiter is variable; initial `σ_R` spans `0.1–1.0` in code units. At 9,072 block-interior initial y faces, the full 3D gradient and source face-opacity formula give median `R=3.841`, median `λ=0.18097` and median local `q_y=cλΔt/(σ_face Δy²)=2.687` (range `0.722–12.279`). These are **initial-state diagnostics**, not the solver's lagged coefficients after the explicit update. The run uses `Δt=3×10⁻⁷`, 8 ranks and one physical step. Initial and final double-HDF fields were compared on identical leaf topology. All solvers preserved positive radiation energy, with `|Δ∫E_r dV|/∫E_r dV ≤9.24×10⁻¹⁵`; no backup event was logged.

| Method | Krylov iterations | True linear relative residual | Newton iterations / final max residual | Final field relative L1 versus strict reference |
|:--|--:|--:|--:|--:|
| FGMRES, no PC | 77 | `9.59e-11` | 1 / `3.00e-12` | `5.19e-13` |
| FGMRES + MG | 11 | `4.93e-11` | 1 / `1.63e-12` | `6.38e-14` |
| Standalone MG | n/a | n/a on the same frozen Schur axis | 5 / `2.17e-11` | `4.42e-13` |
| Strict no-PC reference | 97 | `8.43e-13` | 1 / below `1e-12` | reference |

The two FGMRES variants start from the same initial state and solve the same first frozen Schur system; MG preconditioning cuts its iteration count by 7× here. The standalone MG final **physical field** agrees with the strict reference but its five Newton corrections are not a common-operator Krylov history. The first optically thicker variable-coefficient pilot, job 359886, converged but changed the field by too little to be a useful stress case; its raw input/result remains retained as a pilot. The substantive limiter-active run is job 359892, with independent strict-reference job 359894. Reproducible inputs, generators, Slurm scripts, reducer, full-field CSV and initial-closure JSON are `wor221_varcoeff_*` in this directory; HDF/log/source-binary SHA receipts are in `/home/kosuke/simulation/wor221_226_runs_20261209/wor221_varcoeff_{stress,strict}_job...` and corresponding XD output folders. Their complete compressed raw archive is in Dropbox `AstroResearch/FLD_Paper_WOR213_Review_20261209/raw_packages/wor221_varcoeff_amr_jobs359886_359892_359894.tar.gz`, SHA-256 `e54380f73bdd6894ee047ac301c8aa2baae51ad8d203a0b0fa93d968e23c6172`, checked after download. This is a numerical solver-control supplement, not a new production performance value.

## Is the MG preconditioner fixed?

No for the adopted red-black Jacobi smoother. `src/multigrid/multigrid_driver.cpp` toggles `coffset_` on each V-cycle, changing the red/black sweep order during one FGMRES solve. The diagnostic `ATHENA_WOR221_PC_PROBE=1` found relative additivity and homogeneity defects `2.93e-4` and `3.41e-4`, while repeating the same input without an intervening V-cycle was bitwise reproducible. An otherwise matched plain-Jacobi control produced `~2.5e-16` defects and no drift. This is direct evidence that the effective default MG preconditioner varies with call order. FGMRES is therefore a defensible choice; replacing it by standard GMRES for this default preconditioner is not justified by a fixed-linear-PC assumption. The plain-Jacobi control was a diagnostic, not a recommendation to change the production smoother.

Standalone MG uses the MG backend's own hierarchy, rediscretized coarse operator, correction handoff and post-Schur smoothing path (`src/linear_solver/schur_linear_solver_driver.cpp`; `src/linear_solver/linearMG/linearMG.cpp`). The built-in handoff probe showed that the residual evaluated at `mg_end` can change after boundary reconciliation. Therefore its V-cycle count cannot be plotted as if each cycle were one iteration of the identical frozen FGMRES Schur operator. The final physical fields agree in the controlled tests, but a direct operator/equivalent-cost history has not been established.

## Paper use and remaining work

Candidate supplemental caption: *True residual and correction error for a frozen Schur system in a periodic Gaussian radiation-diffusion test. Unpreconditioned FGMRES and FGMRES with one native multigrid V-cycle per step start from the same initial guess and use the same stopping target. The converged discrete correction and analytic continuum profile are separate references. Per-iteration diagnostic work is excluded from the timing table.*

Suggested Performance text: *For a controlled 8-rank diffusion solve, MG preconditioning reduced the first Schur solve from 90 to 8 FGMRES iterations at true relative residual below `10⁻¹⁰`; the measured complete-step wall time improved from 0.0232 to 0.0213 s. The modest wall gain despite the large iteration reduction reflects the cost of each V-cycle on this small mesh. The production red-black MG V-cycle changes sweep order between calls, motivating a flexible Krylov method.*

Adoption: the uniform convergence figure and qualified tables are usable as **small-system** supplements; do not replace the existing ~92% weak-scaling value. The fixed-AMR pilot supports numerical consistency at one resolution, while its ten-step wall comparison documents a cost reversal between no-PC and MG-PC on that small mesh. The limiter-active variable-coefficient control supports the same-method iteration comparison against a strict discrete reference. Direct-MG cost is measured only as a complete-step method, and common-operator convergence history remains deferred. No solver/default change was made.

## 2026-12-10 convergence/restart supplement

The complete six-panel uniform/AMR convergence history, same-physical-time spatial control, 4–64 restart sweep (180 successful small-mesh timing launches), 3D one-node weak-scaling control, and output-bearing conservation/positivity checks are reported in [WOR221_restart_history_20261210.md](WOR221_restart_history_20261210.md). Figures, reduced CSV, inputs, plotting and diagnostic scripts are in `wor221_restart_analysis/`, `wor221_restart_inputs/`, and the adjacent `wor221_*` files. The fixed publication `src/` tree and solver defaults remain unchanged.
