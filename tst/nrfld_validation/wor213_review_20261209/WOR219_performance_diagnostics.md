# WOR-219: archived final-code performance diagnostics (2026-12-09)

## Provenance and aggregation

The execution source was `54494e9ee31c8abf87e2a7b9429748516383dd5d`
(`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). The current
publication branch has the same `src` tree. No new benchmark was run here.
The ideal rows use exactly 120 valid 90-step launches (10 per condition,
including HD and MHD) from WOR-187, with one warm-up and no output in the
timed window. The table rows use six valid MHD+FLD launches from the
15-step full-node matched benchmark. The archived three-repeat 30-step
weak series is not pooled with the adopted data.

Wall time is the maximum rank's timed seconds divided by steps, then the
median across independent launches. Implicit and explicit times are the
mean of each phase timer across ranks divided by steps, then the median
across launches. The fraction is calculated per launch as rank-mean
implicit time/rank-mean total time, then median; consequently the medians
of the separate columns need not divide to exactly the median fraction.
Observed ranges and per-run values are in `performance_diagnostics.csv` and
the source archives. All timed MHD+FLD steps have exactly one Newton solve,
so FGMRES iterations per step equal FGMRES iterations per solve here.

| EoS / benchmark | Nodes | Ranks | Runs | Wall s/step | Newton/step | FGMRES/solve | MG V-cycles/step | Implicit s/step, rank mean | Implicit fraction |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Ideal / weak | 1 | 112 | 10 | 1.1982 | 1 | 10.000 | 10.000 | 0.6995 | 58.21% |
| Ideal / weak | 5 | 560 | 10 | 1.2803 | 1 | 10.000 | 10.000 | 0.7649 | 59.96% |
| Ideal / weak | 10 | 1120 | 10 | 1.2951 | 1 | 9.833 | 9.833 | 0.7738 | 60.04% |
| Ideal / weak | 20 | 2240 | 10 | 1.3039 | 1 | 9.011 | 9.011 | 0.7779 | 59.62% |
| Material table / matched | 1 | 112 | 3 | 2.1115 | 1 | 10.733 | 10.733 | 0.9402 | 44.02% |
| Material table / matched | 20 | 2240 | 3 | 2.5770 | 1 | 10.067 | 10.067 | 1.2651 | 48.89% |

These are directly measured phase times. **Native MG preconditioner time
alone was not instrumented in the archived 90-step performance records.**
The V-cycle count is one per FGMRES iteration according to the saved
configuration and logs. Neither the V-cycle count nor the total implicit
time determines MG-only time. No MG-only time is imputed for those records.
The separate short diagnostic measurement below estimates that component.

All accepted runs had true linear residual below the configured `1e-8`
target, no backup, and no special linear acceptance. The full per-run
ranges, peak RSS and nonlinear residuals remain in the original CSVs.
The 20-node ideal-gas weak efficiency adopted for Figure 11 remains
91.89% (95% bootstrap interval 89.97–93.49%); this extraction does not
replace it.

## Separate XD MG preconditioner timing diagnostic

The native FGMRES source gained an opt-in, read-only wall timer around
each MG preconditioner application, gated by
`ATHENA_NRFLD_DIAGNOSTIC_MG_TIME`. Solver arithmetic and defaults remain
the fixed source. The diagnostic source SHA-256 is
`a55db0cd6f4c366492caa5b4834e5c7caf2953da15ee229133c525cc43c9f28e`;
the XD diagnostic binary SHA-256 is
`306ccf8fa8923807d5a05c0f0046d8304e5e60839bca019a54c857a42e5b00f1`.
The uninstrumented binary is the archived WOR-187 fixed build. Intel
oneAPI 2025.1, Intel MPI 2021.15 and HDF5 1.14.5 were loaded; the
`wor219_mg_diagnostic_build.sbatch` and
`wor219_mg_diagnostic_fullnode.sbatch` scripts preserve exact commands,
options, binding and input SHA. Slurm jobs 359413 and 359415 each
allocated two M-test-a nodes but used 112 bound MPI ranks on **one
active node**. This is a short component diagnostic, not a new
weak-scaling measurement.

Each variant has one warm-up and 15 measured timesteps. The timer printed
10 MG calls and 10 backend V-cycles per rank per measured step; cycle 0
messages were excluded. All 112 ranks had 15 converged one-Newton-solve
records. The run order was reversed in the second Slurm allocation:

| XD job | Order | Variant | Max-rank wall s/step | Rank-mean implicit s/step | Rank-mean MG s/step | MG / implicit | MG / total |
|:--|--:|:--|--:|--:|--:|--:|--:|
| 359413 | 1 | Baseline | 1.21330 | 0.71834 | — | — | — |
| 359413 | 2 | Timed MG | 1.17357 | 0.67723 | 0.32926 | 48.62% | 28.06% |
| 359415 | 1 | Timed MG | 1.20943 | 0.70845 | 0.33156 | 46.80% | 27.41% |
| 359415 | 2 | Baseline | 1.15934 | 0.66623 | — | — | — |

MG time is the sum of timed preconditioner calls, averaged across ranks
and divided by 15. The implicit and total fractions use corresponding
rank-mean timers, rather than maximum-rank wall. In both allocations the
second run was faster regardless of timer status; differences of 3.3%
and 4.1% in maximum-rank wall exceed any inferable timer effect. The
instrumentation adds clock reads and per-solve MPI-rank printing. Its
overhead cannot be isolated from these A/B runs, and the MG-only times
are **diagnostic estimates with unknown positive overhead**, not exact
production component costs or values for 5–20 nodes. Raw JSON, stdout,
Slurm records and SHA manifests are in local
`/home/kosuke/simulation/wor213_runs_20261209/mg_timing_fullnode_359413`
and `.../fullnode_359415`. The reproducible reduction is
`wor219_mg_timing_reduce.py` and `mg_fullnode_ab_reduction.csv`.

## Benchmark definition

The ideal weak problem is Cartesian periodic, one 64³ MeshBlock per MPI
rank, 112 ranks/active XD2000 node, domain
`[0,7] × [0,4] × [0,4N]` on a `448 × 256 × 256N` grid. At cell centers,
`s=sin(2πx)sin(2πy)sin(2πz)`, `ρ=ρ₀(1+0.05s)`,
`P=P₀(1+0.02s)`, `v=0`, `B=(√3,1,0)`, and
`E_r=a_r(P/ρ)^4`. The input sets `ρ₀=10³`, `P₀=600`,
`γ=5/3`, constant opacity `0.4`, `κ_P=κ_R=1`, and fixed
`dt=10⁻⁴`. Both mixed-frame switches are false. The input and
initialization code are `postmerge_performance_20261206/athinput.weak64`
and `src/pgen/nrfld_lis_performance_ideal.cpp`.

The material-table matched problem uses the historical WOR-201 PGen
overlay, material EoS and opacity assets, and fixed `dt=10⁻⁵`. It has
different physical parameters and build flags; its 2.11/2.58 s values
and 3.16/2.94 cost ratios cannot be compared to ideal rows as an isolated
EoS effect. Reproduction inputs, binary SHA, Slurm allocation and
compiler options are in the original `table_fullnode_20261207` package.

## Reproduce this reduction

From the repository root, call `performance_diagnostics.py` with the
archived 90-step `runs_90step.csv`, full-node `table_fullnode_runs.csv`,
output CSV path, `--weak-archives-dir` and `--table-archives-dir`. The script
requires 120 valid weak and 12 valid table runs, reads per-rank JSON phase
timers, and rejects missing records. The two archive families and their
SHA files live in the existing WOR-187/WOR-201 packages; this report
does not copy or modify them.

## Paper handoff

Suggested sentence: “Across the ten-run ideal-gas weak-scaling series,
each timestep required one Newton solve and a median of 10.0 to 9.01
FGMRES iterations as the active allocation grew from one to 20 nodes.
The measured implicit radiation phase accounted for 58–60% of the
rank-mean wall time. The MG preconditioner was called once per FGMRES
iteration. In a separate one-node, 15-step instrumented diagnostic, MG
calls occupied 0.329–0.332 s/step (47–49% of the implicit phase);
instrumentation overhead and run-order variability limit this estimate.”

Publication status: the archived iteration counts and measured phase
times are ready for a methods/table supplement. The short MG timing
may be used with its instrumentation caveat; it must not replace the
adopted 90-step weak-scaling results.
