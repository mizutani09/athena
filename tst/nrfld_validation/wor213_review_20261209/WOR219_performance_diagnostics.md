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
alone was not instrumented** in the archived performance records; its
fraction of the implicit time is unknown. The V-cycle count is one per
FGMRES iteration according to the saved configuration and logs. Neither
the V-cycle count nor the total implicit time determines MG-only time.
No value is imputed. A new diagnostic build would measure that component
with instrumentation overhead and would remain separate from Figure 11.

All accepted runs had true linear residual below the configured `1e-8`
target, no backup, and no special linear acceptance. The full per-run
ranges, peak RSS and nonlinear residuals remain in the original CSVs.
The 20-node ideal-gas weak efficiency adopted for Figure 11 remains
91.89% (95% bootstrap interval 89.97–93.49%); this extraction does not
replace it.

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
iteration; its standalone wall time was not recorded.”

Publication status: the iteration counts and measured phase times are
ready for a methods/table supplement. A standalone MG time claim is not
supported by the current logs.
