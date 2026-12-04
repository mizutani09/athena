# NR-FLD solver structure and performance gate (2026-12-01)

> この節のLis/CSR対応範囲は2026-12-01時点の記録です。現在の構成は
> [2026-12-02の設計図](nrfld_solver_current_architecture_20261202.md)を参照。

This note applies to experimental commit `f498b73ab` and its descendants. It
does not alter the WOR-114 publication source. The performance questions and
measurement conventions come from Linear WOR-20, WOR-183, WOR-185, and WOR-187.

## Execution path

```mermaid
flowchart TD
    A[main: explicit HD/MHD task list, both RK stages] --> B[gravity MG after stages, if enabled]
    B --> C[update opacity on post-Godunov state]
    C --> D[NewtonRaphsonDriver::Solve_general]
    D --> E[assemble frozen local coupling and diffusion coefficients]
    E --> F[Schur RHS and 7-point operator]
    F --> G{nrfld/linear_solver}
    G -->|mg| H[MG: FMG or MGI/V-cycle]
    G -->|fgmres| I[native flexible GMRES + MG V-cycle]
    G -->|uniform_pcg| J[uniform-grid PCG]
    G -->|lis_user| K[Lis USER Krylov + none/Jacobi/MG]
    H --> L[Newton correction and line search]
    I --> L
    J --> L
    K --> L
    L --> M[nonlinear L2 and max residual acceptance]
    M --> N[FLD boundary/primitive sync and end-of-step opacity]
```

`src/main.cpp` lines 580-640 shows the outer ordering. The explicit timer
includes radiation advection and coupled Riemann/source work. It is therefore
incorrect to identify the implicit `fld_solve` timer with all radiation work.
The Newton driver lives in `src/newton_raphson/Newton_Raphson_driver.cpp` and
calls `linearMGDriver::Solve` for each accepted/retried linear direction.

`src/linear_solver/linearMG/linearMG.cpp` owns the actual dispatch and the
multigrid coefficient hierarchy. The native FGMRES vectors are active-cell
MeshBlock arrays; global dot products use MPI reductions. Each operator
application loads a correction, runs the boundary task, and applies the frozen
Schur stencil. Its right preconditioner invokes one or more MG V-cycles and
permits a variable MG response. This is separate from the outer nonlinear
acceptance and any backtracking.

The Lis path is compiled only with `NRFLD_LIS_SERIAL` or `NRFLD_LIS_MPI` and
is selected only by `nrfld/linear_solver=lis_user`. It packs owned active
cells into a rank-local Lis vector; a USER matrix callback clears correction
buffers, performs the existing Athena++ correction-boundary task, and applies
the same 7-point coefficients. A USER diagonal callback enables Jacobi.
`mg_vcycle` registers an Athena++ MG callback and is restricted here to Lis
FGMRES. The adapter checks Lis solver status and an independently recomputed
true Schur relative residual before handing the correction to Newton. The
currently exposed real-Schur Lis preconditioners are `none`, `jacobi`, and
`mg_vcycle`; toy CSR ILU/AMG experiments are not integrated into this path.

| Setting | Current role | Constraint |
| --- | --- | --- |
| `linear_solver=mg` | Existing default direct MG path | Preserve baseline stopping behavior. |
| `linear_solver=fgmres` | Native flexible Krylov with MG V-cycle | Supports variable preconditioner; reports true linear residual. |
| `linear_solver=uniform_pcg` | Uniform-grid special case | Use only when its symmetry/positivity assumptions hold. |
| `linear_solver=lis_user` | Optional Lis USER matrix-free Krylov | Requires opt-in Lis build; AMR requires explicit experimental flags. |
| `lis_preconditioner=none/jacobi/mg_vcycle` | Real-Schur available PCs | MG V-cycle is only paired with Lis FGMRES. |

The active unknown in the Krylov layer is the radiation Schur correction:
the local gas-radiation coupling has already been eliminated into the
diagonal/RHS. `linear_solver.hpp` defines the seven diffusion coefficients
and seven local coupling/drift coefficients, and `linearMG.cpp` evaluates
their 7-point combination. The toy `LinearOperator`/`VectorOps`/
`Preconditioner` interfaces used for WOR-196 are a standalone prototype;
production still dispatches inside `linearMGDriver`. There is no general
Athena++ solver registry or real-Schur CSR exporter in this branch.

| Input family | Meaning in this branch |
| --- | --- |
| `nrfld/mgmode`, `coarse_operator`, smoother, `npresmooth`, `npostsmooth` | MG hierarchy and V-cycle behavior, including the Krylov preconditioner. |
| `nrfld/fgmres_threshold`, `fgmres_restart`, `fgmres_max_iterations`, `fgmres_mg_vcycles` | Inner Krylov accuracy, memory/restart, work limit, and MG strength; Lis adapter reuses these settings. |
| `nrfld/fgmres_compact_basis`, `fgmres_reuse_basis`, `fgmres_batched_reductions` | Native FGMRES memory and MPI optimization knobs. |
| `nrfld/lis_method`, `lis_preconditioner` | Optional Lis Krylov method and `none`/`jacobi`/`mg_vcycle`. |
| `nrfld/lis_allow_static_amr`, `lis_allow_adaptive_amr` | Explicit experimental gates; both are required for adaptive AMR. |
| `nrfld/nr_threshold`, `nr_max_iterations`, `failure_policy` | Outer nonlinear acceptance and failure handling. These are not replaced by a small Lis residual. |

## Performance methodology

WOR-20's `nrfld_performance` problem provides smooth periodic 3D HD/MHD,
with FLD and gravity variants. Its `performance.py` runner measures rank-local
exclusive main-loop phases, writes per-rank JSON, and checks final fields,
time, Newton convergence, and physical positivity. The pilot here uses 64³
cells, 16³ MeshBlocks, warmup and fixed steps, with 1/2/4 MPI ranks. Median
seconds per step and full ranges are reported; strong-scaling efficiency is
`T(1)/(p*T(p))`. These local measurements are distinct from WOR-183's XD2000
64³-cells-per-rank 1-to-20-node weak scaling. HD/MHD-only vs FLD-on changes
the equations; the ratio is a full-configuration cost comparison, not a pure
linear-solver speedup. A solver A/B must use the same FLD physics and nonlinear
tolerance, and must pass the field and residual gates.

## Local 64³ strong-scaling pilot: existing MG path

The experiment used the frozen `f498b73ab` source snapshot, GCC/Open MPI on
the local WSL host (four physical cores/eight logical CPUs), `-O3`, one thread
per rank, 16³ MeshBlocks, 2 warm-up + 12 measured steps, and two repeats.
All 24 runs passed the runner's finite/positive field, final-time, mass,
and strict Newton-convergence gates. The table shows the median of the
**maximum rank's** measured seconds per step. The 1-rank time of each case
is its own strong-scaling reference.

| Physics | 1 rank s/step | 2 ranks | 4 ranks | 4-rank efficiency | Implicit FLD share at 4 ranks |
| --- | ---: | ---: | ---: | ---: | ---: |
| HD | 0.1102 | 0.0547 | 0.0323 | 85.2% | — |
| MHD | 0.2907 | 0.1574 | 0.0877 | 82.8% | — |
| HD+FLD | 3.3233 | 1.9298 | 1.2640 | 65.7% | 91.3% |
| MHD+FLD | 3.4938 | 2.0429 | 1.3516 | 64.6% | 86.9% |

The implicit share uses rank-mean phase times, whereas the seconds per step
uses the slowest rank. In this pilot, FLD-on costs about 30.1 times HD and
12.0 times MHD at 1 rank, and about 39.1/15.4 times at 4 ranks. These are
whole-configuration ratios, including the changed physics. The HD/MHD-only
windows last 0.39–3.51 seconds and are flagged `short_window`; use their
scaling values only as a local pilot. All FLD windows exceed 10 seconds.

The raw and aggregate values are in `tst/nrfld_solver_poc/` after archival;
the original run root is
`/tmp/wor199-perf-20261201/performance_run_20261201_011900_795326_JST`.
WOR-183/187's separate XD2000 sample gives 1-to-20-node weak efficiencies
of 94.14% (HD), 96.51% (MHD), and 80.78% (selected FLD) with one 64³-cell
block per rank. Its source, problem size, and hardware differ from this local
strong-scaling pilot; those values are context, not pooled measurements.

## Local 64³ cells/rank weak-scaling pilot

The same frozen binaries were reused with the periodic domain tiled so each
rank owns 64³ cells, again 16³ blocks, 2 warm-up + 12 measured steps,
and two repeats. All 24 runs passed the numerical gate. The table gives
median seconds per step and efficiency relative to the same physics at
one rank, `T(1)/T(p)`.

| Physics | 1 rank s/step | 2 ranks | 4 ranks | 4-rank weak efficiency |
| --- | ---: | ---: | ---: | ---: |
| HD | 0.0970 | 0.0938 | 0.1384 | 70.1% |
| MHD | 0.2367 | 0.2813 | 0.4004 | 59.1% |
| HD+FLD | 2.9047 | 3.6370 | 5.7871 | 50.2% |
| MHD+FLD | 3.1663 | 3.8860 | 5.5730 | 56.8% |

HD/MHD-only windows remain below 10 seconds; these are local pilot
numbers. All FLD windows exceed 10 seconds and the total Newton iteration
count is 33 at every rank count in both FLD configurations. For HD+FLD,
rank-mean `fld_solve` rises from 2.63 to 3.30 to 5.25 s/step; the
explicit-integrator rank mean rises from 0.232 to 0.274 to 0.375.
At four ranks, the `fld_solve` rank range spans only about 0.01 s/step,
so load imbalance in this coarse phase does not explain the added time.
The timer does not split MG work, collectives, point-to-point waiting,
and cache/NUMA effects. This local 4-core result does not supersede
WOR-183/187's XD2000 1-to-20-node measurement. Raw results, phase
times, input/binary hashes, and machine options are in
`tst/nrfld_solver_poc/wor199_performance_weak_20261201.csv` and its JSON.

## NR-FLD solver A/B on the same periodic problem

The same 64³ initial state and 1e-8 nonlinear acceptance were run with native
FGMRES+MG and Lis FGMRES+MG, both requesting a 1e-10 true linear residual.
The native MG values above are the baseline. FGMRES and Lis timings below are
single runs per rank; the same-binary repeat gate is still in progress.

| Physics/solver | 1 rank s/step | 2 ranks | 4 ranks | Total linear iterations |
| --- | ---: | ---: | ---: | ---: |
| HD+FLD, MG | 3.323 | 1.930 | 1.264 | not logged |
| HD+FLD, native FGMRES+MG | 4.085 | 2.506 | 1.538 | 266 |
| HD+FLD, Lis FGMRES+MG | 3.632 | 1.994 | 1.310 | 266 |
| MHD+FLD, MG | 3.494 | 2.043 | 1.352 | not logged |
| MHD+FLD, native FGMRES+MG | 4.409 | 2.523 | 1.669 | 266 |
| MHD+FLD, Lis FGMRES+MG | 3.833 | 2.108 | 1.386 | 266 |

All Krylov runs have 40 linear solves across the 14 total steps, no solver
failure, and maximum independently checked relative Schur residual below
7.65e-11. The largest final-field difference from MG is 8.09e-16 on a
component scale. These timings suggest Lis's wrapper is viable on this
uniform 3D sample, but the native and Lis builds differ by the optional
compile/link flag and each Krylov point has one repeat. No production speed
ranking follows from this screen. Raw runs, input and binary hashes are
archived in `tst/nrfld_solver_poc/wor199_performance_20261201.csv` and its
metadata JSON; original run roots remain under `/tmp/wor199-perf-20261201/`.

An additional A/B used **one Lis-enabled binary** for all three solver
settings, removing compiler/link differences. Each point is still one run:

| Physics/solver | 1 rank s/step | 2 ranks | 4 ranks |
| --- | ---: | ---: | ---: |
| HD+FLD, MG | 3.160 | 2.116 | 1.266 |
| HD+FLD, native FGMRES+MG | 3.992 | 2.342 | 1.494 |
| HD+FLD, Lis FGMRES+MG | 3.632 | 1.994 | 1.310 |
| MHD+FLD, MG | 3.429 | 2.129 | 1.405 |
| MHD+FLD, native FGMRES+MG | 4.402 | 2.499 | 1.773 |
| MHD+FLD, Lis FGMRES+MG | 3.833 | 2.108 | 1.386 |

Lis FGMRES is 9–22% shorter than native FGMRES in these six single-run
comparisons with the same binary and the same 266 Krylov iterations. MG and
Lis are close at some ranks; one repeat cannot resolve small differences.
The run-level CSV/JSON is `tst/nrfld_solver_poc/wor199_performance_same_binary_20261201.*`.

## Weak scaling with the same Lis-enabled binary

HD+FLD was also measured with 64³ cells **per rank** on 1, 2, and 4 MPI ranks.
The MG figures are medians of two runs; native and Lis FGMRES each have one
run. All used the same Lis-enabled binary, with 12 measured steps after two
warm-up steps. Weak efficiency is 1-rank time divided by 4-rank time.

| Solver | 1 rank s/step | 2 ranks | 4 ranks | 4-rank weak efficiency |
| --- | ---: | ---: | ---: | ---: |
| MG | 2.905 | 3.637 | 5.787 | 50.2% |
| Native FGMRES+MG | 3.998 | 4.630 | 6.375 | 62.7% |
| Lis FGMRES+MG | 3.419 | 3.766 | 5.513 | 62.0% |

Both FGMRES routes completed on all ranks with 33 total Newton iterations,
40 linear solves, 266 Krylov iterations, and maximum true Schur relative
residual below 7.65e-11. The component-scaled final-field difference from
MG is at most 6.07e-16. Lis's absolute time is shorter on this sample, while
its weak efficiency is essentially the same as native FGMRES. One run per
Krylov point and the variable local WSL host load prevent a reliable solver
ranking. The 30 run-level records and binary/input hashes are in
`tst/nrfld_solver_poc/wor199_performance_weak_solvers_20261201.*`.

## Collapse pilot and failed conditions

The table-EOS first-core input uses Tomida material EOS, Semenov opacity,
MG self-gravity, 32³ root cells with adaptive refinement, and two MPI ranks.
Only two early steps were run. The isolated build snapshot applies the
validated WOR-112 magnetic-energy patch from paper commit `3740c651b`;
the nonmagnetic input sets B=0, so this correction contributes zero. Its
SHA and the asset/binary/input hashes are in
`tst/nrfld_solver_poc/wor199_collapse_nonmag_20261201.json`.

| Solver and inner condition | Newton iterations, steps 1/2 | Linear solves/total iterations | Maximum true linear residual | Whole-run wall |
| --- | ---: | ---: | ---: | ---: |
| Native FGMRES, target 2e-8 with existing 1e-7 inexact cap | 2/2 | 4/447 | 5.73e-8 | 77.41 s |
| Lis FGMRES+MG, exploratory target 1e-6 | 3/4 | 7/478 | 9.93e-7 | 32.23 s |

Both passed their configured nonlinear gate (`nr_threshold=1e-5`).
The component-scaled final-field difference is at most 1.14e-9; the two
final physical times differ by 7.99e-8 code units because the next CFL
step responds to the slightly different state. The whole-run wall includes
MPI launch, diagnostics, output, and initialization; two steps do not form
a stable performance sample. The Lis run takes more outer Newton steps, so
its faster wall time here is not a reason to change the production solver.

With the native target unchanged at 2e-8, Lis FGMRES+MG reached its
300-iteration limit on the second linear system; increasing the limit to
600 still failed. A 1e-7 Lis target also reached 300 iterations. A 1e-6
target passed. An earlier Lis attempt without `lis_allow_static_amr=true`
was rejected by the adapter before solving; adaptive AMR requires both
the static and adaptive opt-in flags. The input, status, iteration count,
and log hashes of each attempt are in
`tst/nrfld_solver_poc/wor199_collapse_attempts_20261201.csv`.

The same source's table-EOS PGen explicitly rejects nonzero B at startup.
We tested the guard with the rotating/magnetized input and did not bypass it.
This limits the table-EOS collapse result to nonmagnetic physics.

An **ideal-EOS** rotating/magnetized collapse smoke test used the repository's
documented `athinput.protostellar_core_fld`, 32³ root cells, 16³ blocks,
2 MPI ranks, and 2 steps. Its initial field is nonzero (`B0=1.29e-4 G`)
and rotates (`vmax=6350 cm/s`). The input's nonlinear threshold is only
`1e-3`; this is a solver/physics path smoke test, not a first-core accuracy
or scaling benchmark. Native FGMRES+MG and Lis FGMRES+MG both completed,
with Newton iterations 2/2 each, four linear solves each, and 163/161
total Krylov iterations. Their maximum true linear residuals are
9.78e-9/9.28e-9 and their final-field component-scale difference is
2.71e-15. Whole-run times of 2.23/1.47 s include MPI startup and output
and are too short for a reliable speed ranking. The isolated build and
input/log hashes are in
`tst/nrfld_solver_poc/wor199_ideal_mhd_collapse_20261201.json`.

A follow-up reused the same isolated binary and ran the ideal-EOS rotating,
magnetized input for **10 steps** on two ranks. Native and Lis FGMRES+MG both
completed with 2 Newton iterations per step, 20 linear solves, 786/788
Krylov iterations, and maximum true Schur residuals 9.86e-9/9.73e-9.
The final-field component-scaled difference is 1.69e-15. Whole-run times
were 6.81/4.44 s, still too short and unreplicated for a performance ranking.
This checks the solver path over a longer early interval; it does not establish
first-core evolution or AMR convergence. Full input/log/binary hashes and
individual step counts are in
`tst/nrfld_solver_poc/wor199_ideal_mhd_collapse_10step_20261201.json`.

## Collapse solver/preconditioner matrix follow-up

A separate [standalone HTML report](nrfld_lis_collapse_solver_matrix_20261201.html)
compares the available solver/PC combinations on the **same isolated binary**
per problem. The runner is `tst/nrfld_solver_poc/run_wor199_collapse_matrix.py`;
its collector checks the input/log/binary hashes, true linear residuals, final
field differences, and finite positive density/pressure/radiation energy.
All runs used two local MPI ranks and 32³ root cells. The table-EOS case
adaptively refines; the ideal-EOS rotating/magnetized case uses a uniform root.
These are early-stage runs, not first-core evolution.

| Problem, complete run | Native FGMRES+MG | Lis FGMRES+MG | Lis BiCGSTAB+Jacobi |
| --- | ---: | ---: | ---: |
| Table EOS adaptive, 4 steps, linear target 1e-6 | 156.56 s; 747 iters | 61.68 s; 759 iters | failed at 300 iters in 2-step screen |
| Ideal EOS rotating MHD, 50 steps, linear target 1e-8 | 45.53 s; 3985 iters | 27.25 s; 4001 iters | 22.85 s; 12094 iters |

The table-EOS 4-step timing has verbose Newton/MG diagnostic output disabled
in **both** solver inputs. A separate verbose 4-step measurement was 148.44 s
for native and 62.03 s for Lis, with the same 747/759 Krylov iterations.
The local pilot thus consistently favors Lis FGMRES+MG in this case, but each
setting was measured once per diagnostic mode and the MPI host was shared.
The final component-scaled field difference is 7.10e-12 and the final
physical-time difference is 1.10e-11 code units. Both maximum true Schur
residuals are below 1e-6. The maximum process RSS reported by `/usr/bin/time`
was 406.8/405.9 MiB, not a sum over ranks.

On ideal EOS at 50 steps, all three methods completed 100 total Newton
iterations and the maximum true Schur residual stayed below 1e-8. The final
component-scaled differences from native are 1.52e-15 for Lis FGMRES+MG and
8.93e-11 for Lis BiCGSTAB+Jacobi. Maximum process RSS was 105.4, 104.4,
and 98.0 MiB, respectively. BiCGSTAB+Jacobi used about three times as many
linear iterations despite the shorter full-run time. Its advantage does not
transfer to the harder table-EOS adaptive system.

The 2-step table-EOS screen covered all 11 exposed Lis methods with Jacobi,
plus FGMRES/GMRES/BiCGSTAB with no preconditioner. Only Lis FGMRES+MG passed
alongside native FGMRES+MG; all other Lis candidates reached `LIS_MAXITER`.
Increasing GMRES+Jacobi and BiCGSTAB+Jacobi to 1000 iterations did not pass.
MG as the standalone solver failed Newton backtracking. On the ideal-EOS
10-step screen, MG with a 1e-8 requested threshold and 100 V-cycle cap did
pass the outer Newton gate, but hit the MG cap 30 times and differed from
native by 1.09e-7. It is not an equal-linear-accuracy result. Other Lis
methods failed by `LIS_MAXITER` or `LIS_BREAKDOWN` as listed in the report.
The table-EOS magnetized PGen guard remains in force; the ideal-EOS MHD
comparison does not validate a magnetized table-EOS collapse.

Archived CSV/JSON: `tst/nrfld_solver_poc/wor199_collapse_matrix_*_20261201.*`.
The `*_table_4step_quiet_*` and `*_ideal_50step_*` files are the successful
performance samples; `*_table_2step_*` and `*_ideal_10step_*` are the method
screens. The aborted-run wall times in the screens are not speed comparisons.

## Reproduction

Run from the experimental worktree, with each output path new and empty.
`performance.py` records the source snapshot and binary hashes; the
Lis build uses the isolated `/tmp/wor196-lis-install` Lis 2.1.26 prefix.

```bash
python3 tst/nrfld_validation/performance.py \
  --cases hd mhd hd_fld mhd_fld --ranks 1 2 4 \
  --resolution 64 --block 16 --steps 12 --warmup 2 --repeat 2 \
  --hdf5-path /usr/lib/x86_64-linux-gnu/hdf5/openmpi \
  --output-root /tmp/a-new-performance-root

# Reuse that result's builds for weak scaling:
python3 tst/nrfld_validation/performance.py \
  --build-root /tmp/a-new-performance-root/performance_run_... \
  --cases hd mhd hd_fld mhd_fld --mode weak --ranks 1 2 4 \
  --resolution 64 --block 16 --steps 12 --warmup 2 --repeat 2 \
  --output-root /tmp/a-new-weak-root

python3 tst/nrfld_solver_poc/run_wor199_collapse_pilot.py \
  --output-root /tmp/a-new-table-collapse-root \
  --assets-root /home/kosuke/simulation/share/protostellar_firstcore_v1_assets \
  --lis-prefix /tmp/wor196-lis-install --ranks 2 --steps 2 \
  --lis-tolerance 1e-6

python3 tst/nrfld_solver_poc/run_wor199_ideal_mhd_collapse.py \
  --output-root /tmp/a-new-ideal-mhd-collapse-root
```

The table-EOS collapse command above reproduces the exploratory successful
Lis setting. To reproduce its stricter failed cases, use a fresh root and
`--lis-tolerance 2e-8` or `1e-7`, with the recorded `--lis-maxiter`.
Do not count a `LIS_MAXITER` or PGen guard as a successful run.

## Reproduce the collapse solver matrix

The following uses the isolated binaries created by the earlier collapse
pilots. Use new empty output roots. The table-EOS binary includes the
isolated WOR-112 energy patch, and its matching Tomida/Semenov assets live
only in that build snapshot. No paper source or worktree is modified.

```bash
python3 tst/nrfld_solver_poc/run_wor199_collapse_matrix.py \
  --problem table --build-root /tmp/wor199-collapse-20261201 \
  --output-root /tmp/new-table-collapse-matrix --steps 4 --ranks 2 \
  --tolerance 1e-6 --quiet-diagnostics \
  --cases native_fgmres_mg lis_fgmres_mg

python3 tst/nrfld_solver_poc/run_wor199_collapse_matrix.py \
  --problem ideal --build-root /tmp/wor199-ideal-mhd-collapse-20261201 \
  --output-root /tmp/new-ideal-collapse-matrix --steps 50 --ranks 2 \
  --tolerance 1e-8 \
  --cases native_fgmres_mg lis_fgmres_mg lis_bicgstab_jacobi
```

Omit `--cases` for the full screened method matrix. `--maxiter 1000` repeats
the Jacobi extension; all standard screens use 300. The collector
`collect_wor199_collapse_matrix.py` rechecks the raw input/log hashes and
final HDF5 fields before archiving. The standalone report is regenerated by
`render_wor199_collapse_matrix.py` from the archived JSON.
