# FLD paper final-source performance: technical report

## Scope and code identity

This report replaces the old, nonmagnetic HD+FLD Figure 11 measurements with
HD, MHD, and MHD+FLD measurements from commit
`c1601bde19c4589ff4ab406f324e75686f24ef56` (`src` tree
`6c12005803535e0e57a4dd1e751db847fed7482f`). The independent worktree,
remote source inventory, build configuration, input and binary hashes are in
`METHODS_AND_PROVENANCE.md`. The solver and all files under `src/` are unchanged.

## Measurement and physical control

The weak-scaling experiment repeats the same smooth, periodic unit-length
fluid and radiation state as the domain expands. Every MPI rank owns one
64³-cell block at the same cell width and fixed `dt=1e-4`; 112 ranks occupy
each active XD2000 node. The calculation uses double precision, VL2+PLM,
HLLC HD, HLLD MHD, and native Newton–FGMRES+MG MHD+FLD. Strict nonlinear and
true linear targets are `1e-8`; no experimental FMG predictor or tolerance
relaxation is enabled. Thirty post-warm-up cycles form each timing window.
The wall time is the maximum rank-local window divided by 30. The median of
three independent runs is plotted, with their observed min–max range.

The 1-active-node configuration reserves two exclusive nodes because of the
partition's minimum allocation but places all 112 ranks on exactly one.
Placement is recorded. All variants use CPU core binding and identical MPI
mapping, input family, timestep and timing method. Initial and final HDF5
output occur outside the timing window. Each run's per-rank JSON and MaxRSS,
solver log, module list, Slurm allocation, and placement are archived.

## Weak-scaling results

The following are measured medians. Throughput is in million zone updates
per second per rank; efficiency is relative to each variant's 1-node median.
The linked JSON and CSV retain the three individual measurements, ranges,
solver iterations and memory data.

| Nodes | Ranks | Physics | s/step | Million zone updates/s/rank | Efficiency | Peak RSS/rank (MiB) |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | 112 | HD | 0.067199 | 3.9010 | 100.0% | 569 |
| 1 | 112 | MHD | 0.171766 | 1.5262 | 100.0% | 732 |
| 1 | 112 | MHD+FLD | 3.114580 | 0.08417 | 100.0% | 1246 |
| 5 | 560 | HD | 0.070545 | 3.7160 | 95.3% | 621 |
| 5 | 560 | MHD | 0.177147 | 1.4798 | 97.0% | 785 |
| 5 | 560 | MHD+FLD | 3.224524 | 0.08130 | 96.6% | 1313 |
| 10 | 1120 | HD | 0.070741 | 3.7057 | 95.0% | 625 |
| 10 | 1120 | MHD | 0.178687 | 1.4671 | 96.1% | 787 |
| 10 | 1120 | MHD+FLD | 3.367354 | 0.07785 | 92.5% | 1314 |
| 20 | 2240 | HD | 0.071857 | 3.6481 | 93.5% | 623 |
| 20 | 2240 | MHD | 0.180302 | 1.4539 | 95.3% | 798 |
| 20 | 2240 | MHD+FLD | 3.210853 | 0.08164 | 97.0% | 1316 |

The 20-node job 356855 completed. All 36 weak-scaling runs passed the
numerical and measurement validator. The 20-node FLD efficiency is a raw
wall-time ratio: FGMRES work falls to 271 iterations per 30-step window,
from 300 at one node and 286 at ten nodes, so the 97.0% figure combines
scaling with a changing solver workload. It must not be interpreted as a
pure communication efficiency.

Across the completed 1-, 5-, 10- and 20-node MHD+FLD groups, each 30-step measured
window has 30 converged Newton updates. FGMRES iterations and inferred MG
preconditioner V-cycles are 300 for 1 and 5 nodes, 286 for 10 nodes,
and 271 for 20 nodes. The largest true linear residuals are `8.23e-9`,
`2.19e-9`, `9.96e-9` and `5.77e-9`;
the largest nonlinear L2 residuals are
`2.31e-11` and `2.27e-11`. No backup event occurred. The implicit solve
occupies about 84.3% of rank-local measured wall time. The MG V-cycle number
is inferred from the logged preconditioner applications and is not an
independently instrumented counter.

## Matched MHD to MHD+FLD cost

The historical WOR-201 table-EOS benchmark PGen was brought from commit
`bb908fa7` into isolated copies of the fixed final-source tree. No fixed
source file, solver algorithm or default was changed. Both variants used the
same old material-EOS and opacity-table input, fluid state, grid, fixed
`dt=1e-5`, exclusive M-test-a allocation, rank binding, and matched
`-O3 -ipo -xhost -qno-openmp-simd` builds. The last flag was required to
compile the preexisting table-EOS error path with this compiler and applied
equally to MHD and MHD+FLD. One warm-up step precedes 15 timed steps; each
configuration has three independent runs.

| MPI ranks | MHD s/step | MHD+FLD s/step | Cost ratio | Peak RSS/rank MHD→FLD | Implicit solve fraction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.436885 | 2.525780 | 5.781 | 296.0→705.2 MiB | 67.44% |
| 8 | 0.514819 | 2.728410 | 5.300 | 367.6→775.4 MiB | 68.42% |

All 12 table-EOS runs passed the measured-window and numerical checks. Both
variants advance the same physical interval `1.5e-4`; median timed wall
times are 6.553→37.887 s (1 rank) and 7.722→40.926 s (8 ranks). Paired
ratios span 5.705–5.901 and 5.287–5.325. Each FLD run has 15 converged
Newton steps and 93/94 FGMRES iterations at 1/8 ranks. Maximum true linear
residuals are `9.98e-9`/`9.71e-9`, and maximum nonlinear residuals are
`1.80e-11`/`1.89e-11`. No backup event or special linear acceptance occurred.
The pilot confirmed bitwise identical initial fluid and magnetic fields.
See `TABLE_EOS_OVERLAY_PROVENANCE.md`, `table1_table_runs.csv` and
`table1_table_summary.json` for full provenance and repeat values.

The following *ideal-gas/constant-opacity* control is a distinct physical
configuration. Its 16× ratio also exposed a genuine final-source
implicit-solver performance regression against the old ideal-gas code;
see `COST_RATIO_DIAGNOSIS.md`.

| MPI ranks | MHD s/step | MHD+FLD s/step | Cost ratio | Peak RSS/rank MHD→FLD | Implicit solve fraction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.110443 | 1.808262 | 16.373 | 288.7→743.1 MiB | 80.94% |
| 8 | 0.131095 | 2.006246 | 15.304 | 349.2→810.9 MiB | 81.55% |

All 12 individual runs passed the measured-window and solver checks. Both
physics variants advance 15 steps of `1e-4`. Their median measured times
for the same physical interval `0.0015` are 1.657→27.124 s (1 rank) and
1.966→30.094 s (8 ranks). Paired ratios span 16.219–16.382 and
15.204–15.446. Every FLD run has 15 converged Newton steps, 91 FGMRES
iterations, a maximum true linear residual of `9.86e-9`, and no backup.
The saved one-rank initial primitive fields agree to a maximum
`2.27e-13` absolute difference (`2.17e-16` relative to the field scale);
velocities and magnetic fields agree exactly. All initial density, pressure
and radiation-energy values are positive. The field comparison is saved as
`matched_ideal_initial_state_validation.json`.
The ideal-gas ratio must not replace the table-EOS Table 1. The earlier
table-EOS job used a different source and a shared node; the new table-EOS
measurements use the final solver source and exclusive nodes. The ideal-gas
control additionally changes EOS, opacity treatment, fluid state, timestep
and SIMD flag relative to table EOS. Crucially, a same-input old/final
*ideal-gas* A/B experiment gives an implicit-phase median of 0.253 versus
1.535 s/step with identical 106 measured FGMRES iterations. The final
legacy-mode code repeatedly evaluates getenv-based interface predicates
inside its nonlinear residual and Schur matvec loops. A disposable
diagnostic build that fixed one already-false predicate reduced the
instrumented Schur matvec from 5.476 to 0.422 s over the full run. The
frozen-source Figure and Table retain the unchanged binaries; this
regression should be resolved before treating them as optimized performance.

## Numerical screening and exclusions

The final 1-rank pilot converged for HD, MHD and MHD+FLD. A separate
output-enabled MHD+FLD pilot found finite, positive density, pressure and
radiation energy, mass drift `6.03e-15`, and gas-plus-radiation energy drift
`-1.93e-10` over four steps. The timestep is well below the explicit CFL
limit for the common physical state.
The four-cycle pilot elapsed times and peak RSS were 1.42 s/222 MiB (HD),
1.14 s/289 MiB (MHD), and 9.94 s/743 MiB (MHD+FLD); these include setup
and output and are not used as performance results. The production validator
checks every
rank's 30-step window, timestep, cell count and completion, and the logged
nonlinear and true linear convergence. Every completed weak-scaling run is
valid. Early pilots using the separate `nrfld_performance` PGen failed strict
Newton convergence and were excluded; the failed logs and reasons are
preserved. An initial invalid output request was corrected before production
runs. No nonconverged or incomplete run appears in the plot.

## Performance interpretation and possible follow-up

The 1- and 5-node MHD+FLD runs show that the implicit solve dominates this
configuration's time, while the observed loss to five nodes is only 3.4%.
The median-rank implicit phase rises from 2.625 to 2.720 s/step, accounting
for about 0.095 s of the 0.110 s/step increase in total wall time; rank
waiting is included in these phase timers.
The controlled A/B profile now identifies a major legacy-mode cost in
repeated interface-mode predicates inside cell and face loops. This is a
candidate for a separately validated source change that hoists mode
evaluation without changing prototype/AMR semantics. The performance
campaign keeps the frozen solver, ordinary build flags and strict
convergence settings. The 20-node 97.0% FLD weak efficiency reflects fewer
FGMRES iterations as well as scaling.

## Reproducibility and handoff

Use `athinput.weak64`, the archived table-EOS input/PGen,
`run_weak.sbatch`, `run_matched_table_overlay.sbatch`, the
analysis and plotting scripts, and the raw archives in this directory.
`METHODS_AND_PROVENANCE.md` lists hashes, hardware, build flags, old-result
context, validation and known limitations. The full initial field files,
build tree and logs are retained at
`/work/mizutaniks/fld_final_perf_20261206/` on XD2000. The paper editor
should review the confirmed ideal-gas solver cost regression documented in
`COST_RATIO_DIAGNOSIS.md` before adopting Figure 11 as final performance;
Table 1 should use the table-EOS overlay results above if reporting this
frozen code.
