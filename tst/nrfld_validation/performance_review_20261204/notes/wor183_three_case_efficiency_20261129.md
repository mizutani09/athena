# WOR-183: 3-D applications and 64³ sample scaling (29 November 2026)

All times below are the median of two XD2000 runs in seconds per measured
step, taken from the **maximum rank** in each run. The first step is
excluded. The 3-D application runs and the sample's 1/5/20-node runs used
M-test-a; the sample's 10-node run used M-large-a. Collapse and convection
hold the global 3-D restart fixed, so
`strong efficiency = T(reference)/T(N) × reference ranks/N`. The sample has
one 64³ MeshBlock per rank, so its work grows with rank count and
`weak efficiency = T(reference)/T(N)`. These efficiency types are not
interchangeable. Node-hour/step is `nodes × seconds/step / 3600` and measures
charged compute time, not time to solution alone.

## 3-D protostellar collapse: fixed restart, 10 cycles

Jobs 351166 (64 ranks), 351176 (224), and 351171 (560) used matched
control and `matvecfacefast` source on M-test-a. One warmup and nine timed
steps per run; two runs per variant and rank count. The patch bypasses the
conservative AMR interface correction only on ordinary same-level/interior
faces in the FGMRES local matvec. The original AMR correction remains on
coarse/fine interfaces.

| Ranks / nodes | Control s/step | Face-fast s/step | Face-fast gain | Control strong efficiency vs 64 | Face-fast strong efficiency vs 64 | Control / face-fast node-hour per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 / 1 partial | 9.331042 | 7.285904 | 21.92% | 100% | 100% | 0.002592 / 0.002024* |
| 224 / 2 | 2.964089 | 2.450088 | 17.34% | 89.94% | 84.96% | 0.001647 / 0.001361 |
| 560 / 5 | 1.501683 | 1.213830 | 19.17% | 71.01% | 68.60% | 0.002086 / 0.001686 |

*The 64-rank run occupies one whole XD2000 node; the node-hour figures use
one allocated node. Dividing by 112 ranks would understate its charge.
The optimized efficiency percentage is slightly lower because faster local
work exposes the unchanged fixed/scaling overhead. Absolute time and
node-hours improve at every measured rank count. In this window, two nodes
give the lowest node-hour cost, while five nodes minimize latency.

All runs retained 3 Newton iterations/step, 120 Allreduce calls/step, and
maximum true residual near `2.034291e-7`. Job 351170 compared saved 3-D
fields: FLD fields match bitwise, all but one hydro component match bitwise,
and that component differs by at most `5.82e-11` absolute. Conservation
history columns 0–18 differ by at most `2.09e-11` relative to column scale.
The near-cancelling column 23 has `1.14e-11` absolute difference. See
`wor183_implicit_hotspots_20261129.md` and the remote comparison JSON at
`runs/application_mgfast_screen_351170/matvecfacefast_fields_comparison.json`.
The tested patch is `wor183_matvecfacefast_candidate.patch` against the frozen
remote source; the current local solver tree has a different composition,
so these measurements are not a claim about its present binary.

## 3-D convection: fixed restart, 30 cycles

The source-matched control in jobs 351173 and 351174 used one warmup and
29 timed steps, two repeats, MGI-first, FGMRES tolerance `1e-5`, and
load-balancing weight 0.50.

| Ranks / nodes | Control s/step | Strong efficiency vs 112 | Node-hour/step |
| --- | ---: | ---: | ---: |
| 112 / 1 | 1.955640 | 100% | 0.000543 |
| 560 / 5 | 0.481451 | **81.24%** | 0.000669 |

Thus five nodes give 4.06× lower latency for 5× nodes, at 23.1% more
node-hours/step. The 560-rank FLD solve is 0.311663 s/step, about 64.7%
of the total; explicit integration is around 0.092 s/step in the earlier
phase profile. Both controls retain 3.586 Newton iterations/step; the
maximum true residual is around `4.94e-6`. The candidate that calls
`MPI_Iprobe` only once per boundary receive invocation is **4.66% slower**
at 560 ranks (0.503874 s/step median), with no meaningful residual or
iteration improvement. It should stay disabled.

The instrumented 560-rank run (job 351160) ranks the inclusive nested
timers as Newton solve 9.345 s/run, MG V-cycle 4.923, FGMRES MG
preconditioning 4.476, and Newton defect norm 1.733; the fine smoother
kernel is only 0.640. Nested values overlap, and instrumentation affects
wall time. At 112 ranks, the boundary receive routine runs about 5.09
million times per rank, often as unsuccessful task-loop polls. This is a
task progress/arrival diagnostic, not a network latency measurement.

## Table-free 64³ MeshBlock/rank sample: weak scaling, 30 cycles

Jobs 350898, 350913, and 350914 used one warmup and 29 timed steps with
FMG/MGI 2+2 unchanged. The FLD row below consistently uses the opt-in
hydro/diffusion closure build. HD and FLD share the table-free problem.

| Physics | 112 ranks / 1 node | 560 / 5 | 1120 / 10 | 2240 / 20 | Weak efficiency 112→560 | 112→2240 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HD | 0.068024 | 0.070515 | 0.071018 | 0.071242 | 96.47% | 95.48% |
| MHD | — | — | 0.188323 | 0.180594 | — | — |
| FLD | 0.953800 | 1.097159 | 1.204443 | 1.256754 | **86.93%** | **75.89%** |

The original FLD build in job 350898 took 0.998117/1.100305 s/step at
112/560 ranks. Those times imply **90.71%** weak efficiency under the
definition above. The old summary JSON and prior note print 90.35%, which
does not reproduce from their own displayed times; the formula-derived
90.71% is used here. The two-repetition 112-rank original FLD times span
0.935230–1.061004 s/step, so a few tenths of a percent in the ratio are
not significant. The opt-in shortcut barely helps at five nodes (0.29%).

With one block/rank, FLD/HD step cost is 14.02× at 112 ranks, 15.56× at
560, and 17.64× at 2240. The separate one-rank, same-compiler sample
job 351080 measured HD 0.045337 and FLD 0.210547 s/step (4.64×); an
opt-in CFL sound-speed reuse reduces the latter to 0.199238 (4.39×).
That reuse **regressed** the full 560-rank 3-D convection run by 2.01%, so
the 4.39× figure is a sample-specific result and is not the production
configuration. The single-rank and multinode cost ratios also have
different Newton counts and cannot be treated as the same workload.
At 10/20 nodes, MHD costs 2.65×/2.53× HD and has a nominal 104.3%
10→20 weak efficiency. The value over 100% reflects run variation;
the 10-node result also used a different queue.

For context, the Athena++ paper's 64³ block/rank HD/MHD weak-scaling
result is 97%/95% from 8 to 250 nodes on a different machine
([Stone et al. 2020, §III.6.3](https://arxiv.org/html/2005.06651)).
The sample FLD result trails our same-machine HD and the paper's HD/MHD
results. Its 20-node scaling is a meaningful XD2000 measurement, not a
hardware-normalized cross-code speed ranking. The 3-D restarts above are
more representative for optimization decisions than this synthetic sample.

## Next measured targets

1. **Collapse:** integrate the face-fast change into the appropriate
   conservative source branch, then reprofile 560 ranks. If local matvec
   remains dominant, vectorize/hoist ordinary-face coefficients while
   retaining AMR interface arithmetic and the 3-D field gate. Next known
   child is face synchronization (5.12 of 31.24 profiled operator seconds
   at 64 ranks).
2. **Convection:** break the MG boundary routine into successful receives,
   failed polls, and rank/level arrival time. The no-Iprobe and single-Iprobe
   experiments both regressed; a change in task scheduling or message
   packing needs a source-matched five-node A/B run. The V-cycle and Newton
   norm deserve attention before the small smoother arithmetic kernel.
3. **Sample:** retain FMG/MGI 2+2 and test vectorized closure/defect
   arithmetic and coefficient reuse with the 64³ table-free input. Gate
   against the 3-D restarts: a one-rank shortcut already failed the
   convection performance gate. PMU counters are available for per-process
   core/cache events on XD2000, so instruction, cycle, and cache-miss
   changes can be checked without user action.

Source data on XD2000:
`runs/application_mgfast_screen_{351166,351176,351171,351173,351174}/aggregate.json`,
`paper64_runs/five_x_long_multinode_350898/summary.json`, and job outputs
for 350913/350914. The figures above use completed runs; newer sample
optimization jobs are tracked in `wor183_sample_weak_optimization_20261129.md`.

A provisional, publication-oriented figure package with raw two-repeat CSVs,
Matplotlib source, SVG/PDF exports, and caption drafts is in
`tst/nrfld_validation/wor183_paper_scaling_draft_20261129/`. The Dropbox
copy is `/AstroResearch/Athena_FLD_WOR183_Scaling_Figures_20261129/`.
