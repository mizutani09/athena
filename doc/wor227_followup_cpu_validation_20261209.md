# WOR-227: FLD CPU follow-up gates (2026-12-09)

## Fixed source and interpretation

All speed and inner-tolerance runs below use the pinned paper-computation
source `54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src/` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`. The native FGMRES+MG
binary is XD build job `360357`, SHA-256
`0145c278b803bc3366f1358b1adfdf229c1151b07f653bcfb1ce48233a14b134`.
The benchmark is the existing 3-D periodic coupled HD+FLD ideal-gas problem;
it is a smooth solver performance proxy, not a conservative AMR or physical
application acceptance test. The source input SHA-256 is
`1861f92df05ac530248fe06a9c20e25faf2c0836a5406c2e7c7e181b029f5cbb`.
Short timing runs remove only the HDF output block; their effective input
SHA-256 is
`0466a2b32c2ba12a5947f0a3e6a6155dedcf7bc5f2bd05962553ff7e74d2b697`.
All runs keep `dt=1e-5`, `nr_threshold=1e-8`, abort-on-failure, native MG,
and the exact runtime overrides in each Slurm receipt. `M-test-a` jobs used
Intel 2024.0, Intel MPI 2021.13, HDF5-parallel 1.14.5 and one thread/rank.

## Inner FGMRES tolerance screen

Jobs `360669` (128³ cells, 64³ blocks, 8 ranks) and `360663` (256³ cells,
64³ blocks, 64 ranks) each alternated A1/B1/C1/C2/B2/A2 on one node, with
one warmup plus 19 measured cycles. A=`1e-8` (source default), B=`1e-6`,
C=`1e-5`. The node snapshots for the 64-rank job show only this job in all
arms. Every arm completed 20 strict Newton convergences. Same-tolerance
histories and FGMRES iteration sequences are identical across the repeated
arms. The tolerance changes the linear stopping point, so exact state
identity between A/B/C is not expected.

| Cells / ranks | FGMRES tolerance | FGMRES iterations, 20 calls | Max true relative linear residual | Max-rank FLD solve seconds, pair | Relative FLD time vs `1e-8` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128³ / 8 | `1e-8` | 137 | `8.92e-9` | 8.298 / 8.122 | 1.000 |
| 128³ / 8 | `1e-6` | 112 | `2.65e-7` | 7.054 / 7.207 | 0.869 |
| 128³ / 8 | `1e-5` | 86 | `9.85e-6` | 6.091 / 5.925 | 0.732 |
| 256³ / 64 | `1e-8` | 155 | `9.67e-9` | 10.386 / 10.404 | 1.000 |
| 256³ / 64 | `1e-6` | 112 | `2.72e-7` | 7.857 / 7.771 | 0.752 |
| 256³ / 64 | `1e-5` | 90 | `9.997e-6` | 7.003 / 6.992 | 0.673 |

At 64 ranks, the total max-rank wall medians are 15.584 s (A), 12.913 s
(B), and 12.136 s (C), corresponding to about 17.1% and 22.1% whole-run
reductions for B and C. This is one same-node allocation; the paired order
and agreement of repeated arms limit drift, but it is not an uncertainty
estimate over different node allocations.

For the 64-rank case, maximum printed-history differences from A are
`1.66e-11` in total energy and `2.13e-11` in radiation energy across all
cycles; relative to their column scale these are about `1.84e-14` and
`3.22e-11`. Mass differs by at most `1.14e-13`. The maximum nonlinear
`newton_max` remains below `2.57e-10` in A/B and `1.21e-11` in C, well
inside the configured `1e-8` gate. The smaller 8-rank C case had a maximum
`newton_max=8.48e-9`, still below that gate.

Field-output job `360670` repeated A/B/C at 128³/8 ranks with the original
input's HDF block enabled, with final snapshot at cycle 20 and code time
`2e-4`. It retained all 20 strict Newton convergences and the same total
FGMRES iteration counts as job `360669`. The saved float32 `rho`, `press`
and `Er` arrays are elementwise identical across A/B/C; each velocity
component differs by at most one float32 step (`9.095e-13`, about
`5.99e-8` of its component scale). This field test cannot resolve smaller
than float32 differences. Full-precision history and true-residual checks
provide the tighter numerical evidence stated above.

The looser inner tolerance is a **measured runtime option for this smooth
proxy**, not a new global default or paper-application setting. The
different linear residual and iteration count must be retested on each
physical problem before adoption.

## MG receive/progress diagnostic

Diagnostic source branch `codex/wor227-fld-mg-diagnostic-20261209` commit
`41f2876a8`, `src/` tree `973ea5d83035da38bcbe24e717d88b3db0ae30a2`
adds per-MG-level counts and `MPI_Wtime` around `MPI_Iprobe`, `MPI_Test`,
and the full receive routine. XD build job `360646` binary SHA-256:
`497ef468d8e79cf9e6a694c825b9d9ea94253ae5eebd0f7eb93289408521cabb`.
These timings include instrumentation overhead and are **not** baseline
speed A/B measurements. The receive routine time is only time inside
calls; it does not measure waiting between task-list retries or isolate
network latency.

| Diagnostic job | Layout | Median receive calls/rank | Median probe/test calls/rank | Median completed tests/rank | Median receive/probe/test seconds/rank |
| --- | --- | ---: | ---: | ---: | ---: |
| `360672` | 128³, 64³ blocks, 8 ranks | 1,003,952 | 2,915,809 | 126,360 | 1.021 / 0.664 / 0.190 |
| `360675` | 128³, 32³ blocks, 8 ranks | 353,529 | 1,437,113 | 615,600 | 0.906 / 0.481 / 0.212 |
| `360667` | 256³, 64³ blocks, 64 ranks | 132,486 | 390,090 | 141,960 | 0.264 / 0.139 / 0.046 |
| `360668` | 256³, 32³ blocks, 64 ranks | 267,973 | 1,410,883 | 691,600 | 1.157 / 0.518 / 0.314 |

The 64-rank 64³ layout is the primary FLD solve baseline and has one
block/rank. Its probe and test calls together account for about 0.185 s/rank
over *all 12 cycles*, while the instrumented binary's FLD solve timer is
about 5.75 s/rank for 11 measured cycles; even a perfect elimination of
those timed calls would not explain a large whole-FLD speedup. In the
32³ layout, repeated per-block boundary work is much larger. However the
non-instrumented fixed binary was already 27.7% slower in FLD solve for
that layout; a proposed batch implementation would need to overcome its
extra block and hierarchy costs, not just reduce message count. The two
finest MG levels account for about 79% of receive-routine time in the
64³/64-rank diagnostic and 72% in the 32³/64-rank diagnostic. Do not
interpret a large count of unsuccessful polls as proof of MPI wait time.
The 8-rank jobs shared their node with other allocations, whereas the
64-rank job snapshots contained only their own job. Consequently the
8-versus-64-rank polling counts and times are not a clean scaling pair.

For the 8-rank layouts, fixed-source controls `360674` and `360676`
matched their instrumented partners `360672` and `360675` exactly in HST
bytes, strict Newton count, and total FGMRES iterations (81 each). At
64 ranks, diagnostic jobs `360667` and `360668` likewise have byte-identical
histories to the fixed-source jobs `360366` and the B1 arm of `360378`,
respectively. These checks show that the counters did not change the tested
solutions.

## Decision and receipts

The current source's centered-face fast-path trial has its own numerical
and timing record in `wor227_facefast_current_20261209.md` on branch
`codex/wor227-facefast-current-trial-20261209`; it was not selected on
the available 100-cycle Test C timing. For the smooth periodic proxy,
inner FGMRES tolerance has a substantial measured benefit without changing
the Newton gate, but needs application-specific qualification. MG rank-pair
aggregation remains unjustified at the fastest one-block/rank FLD layout.
The next communication experiment should start only after a production-like
3-D workload shows a material per-level boundary wait; reusing descriptors
or altering polling before that would be a speculative code change.

Machine-readable summaries are under `doc/wor227_cpu_results_20261209/`.
Raw receipts are local in
`/home/kosuke/simulation/athena-wor227-results-20261209/` and on XD in
`/work/mizutaniks/wor227/fld_3d_layout_20261209/`.
