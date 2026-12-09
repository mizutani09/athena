# WOR-227: CPU smoother trial and rank placement (2026-12-09)

## Scope and fixed workload

The fixed FLD paper source remains `54494e9ee31c8abf87e2a7b9429748516383dd5d`
(`src/` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). The workload is
the three-dimensional coupled HD+FLD periodic ideal-gas problem in
`inputs/radiation/athinput.nrfld_lis_performance_ideal_64`, with all three
coordinates varying and native FGMRES+MG. It uses one XD M-debug node,
Intel 2024.0, Intel MPI 2021.13, parallel HDF5 1.14.5, one thread per rank,
and `-O3`. The original input SHA-256 is
`1861f92df05ac530248fe06a9c20e25faf2c0836a5406c2e7c7e181b029f5cbb`;
the short-run input, with only the HDF5 output block removed, has SHA-256
`0466a2b32c2ba12a5947f0a3e6a6155dedcf7bc5f2bd05962553ff7e74d2b697`.
Every job retains its exact runtime overrides, binary hash, module list,
Slurm snapshots, rank-level timers, stdout, history and output checksums.
These short runs are performance probes, not a paper-result regression.

## Explicit seven-point smoother trial

Trial branch `codex/wor227-smoother7-trial-20261209` at `d0554986c` has one
source change: explicitly spell out the six off-diagonal products in
`ApplyMatrixOffDiagonal` for the standard seven-point operator, retaining
the original accumulation order. The experimental 27-point path retains its
original loop. Trial `src/` tree: `48a6b5eb446580bf59fb713eb520971d1a976391`.
XD build job `360384` overlaid only this file on the fixed source, using
the same configure arguments as baseline build `360357`. Baseline binary
SHA-256: `0145c278b803bc3366f1358b1adfdf229c1151b07f653bcfb1ce48233a14b134`;
trial binary SHA-256:
`9932fbc1e5ce294efc58126972941913234c6867ef186614322e9b5d16c2c7f0`.

Each A1/B1/B2/A2 job alternated baseline/trial/trial/baseline on the same
node, 64 ranks, total 256³ cells, `dt=1e-5`, 30 cycles, one warmup cycle,
FGMRES restart 10/max 300. Every arm completed 30 strict Newton solves
with the same 30-call/233-iteration FGMRES sequence. A1 and A2 histories
are byte-identical. The trial histories differ from the baseline by at most
`2.274e-13` in any printed history field. Node snapshots show no other
Slurm job in either arm.

| Job | MeshBlock layout | Baseline FLD max-rank seconds (A1/A2) | Trial (B1/B2) | Trial / baseline median |
| --- | --- | ---: | ---: | ---: |
| `360385` | 64³ × 4³, one block/rank | 15.733 / 15.856 | 16.737 / 16.261 | 1.045 |
| `360389` | 32³ × 8³, eight blocks/rank | 19.812 / 21.561 | 20.822 / 20.591 | 1.001 |

The explicit stencil is **rejected** for integration: it slowed the
one-block/rank workload and did not establish a gain in the eight-block
layout. The within-job drift in the latter pair makes a small difference
unresolvable. The cause of the slower generated code was not isolated.
Do not extrapolate these numbers to other CPUs or physics problems.

## Fixed-source rank placement

Job `360390` compares 64 with 112 MPI ranks on one node using only the fixed
baseline binary, with 32³ × 8³ blocks and total 256³ cells. A1/B1/B2/A2
means 64/112/112/64 ranks, with `dt=1e-5`, 20 cycles and one warmup cycle.
All arms completed 20 strict Newton solves and the same 20-call/155-iteration
FGMRES sequence. Same-rank histories are byte-identical. The largest
printed history difference across rank counts is `3.956e-11` (near
roundoff on the global energy scale). The Slurm snapshots recorded only
this job throughout.

| Ranks | Max-rank FLD seconds, two arms | Median |
| ---: | ---: | ---: |
| 64 | 11.303 / 11.232 | 11.267 |
| 112 | 9.016 / 8.941 | 8.979 |

With this fixed layout, 112 ranks reduced FLD time by **20.3%** and total
wall time from 15.86/15.79 to 12.28/12.15 seconds. This is rank-placement
tuning, without a code change. Job `360394` directly compares the best
64-rank layout (64³ blocks) with the 112-rank layout (32³ blocks) under the
same 20-cycle condition. All four arms completed 20 strict Newton solves
and the same 20-call/155-iteration FGMRES sequence. The two same-layout
histories are byte-identical. Cross-layout printed history differs by at
most `4.752e-11` in absolute value. Only this job appeared in its Slurm
node snapshots.

| Layout | Max-rank FLD seconds, two arms | Total wall seconds, two arms | Max-rank explicit integrator seconds, two arms |
| --- | ---: | ---: | ---: |
| 64³ blocks, 64 ranks | 8.938 / 8.848 | 13.347 / 13.273 | 3.562 / 3.570 |
| 32³ blocks, 112 ranks | 9.006 / 8.957 | 12.227 / 12.168 | 2.989 / 2.947 |

The 112-rank layout is **1.0% slower in FLD solve** and about **8.4% faster
in whole-run wall time** on this short workload. The whole-run improvement
comes mainly from the explicit integrator; it is not evidence for a faster
MG implementation. For an FLD-specific benchmark here, use 64³ blocks/64
ranks. For time-to-solution of this coupled one-node workload, 32³
blocks/112 ranks is the measured faster placement. Treat both as local
settings for this XD CPU and workload, not a general tuning rule.

The earlier MG topology diagnostic found no peer with more than one
block-neighbor edge in the 64³/64-rank layout, so H92-style rank-pair
aggregation cannot combine different block messages in this FLD timing
baseline. The 32³ layouts have several remote edges per peer but were
slower at 64 ranks; at 112 ranks they match the best FLD solve time only
through extra core use. There is no measured CPU MG gain that warrants an
aggregation implementation now. Revisit that path only with a workload
where multiple blocks per rank are required and boundary MPI wait is
shown to dominate. This decision does not preclude separate work on the
explicit transport path.

## Receipts

Local raw receipts: `/home/kosuke/simulation/athena-wor227-results-20261209/smoother7_20261209/`.
Rank comparison receipts: `/home/kosuke/simulation/athena-wor227-results-20261209/rank_ab_20261209/`.
Best-layout comparison receipts:
`/home/kosuke/simulation/athena-wor227-results-20261209/best_layout_ab_20261209/`.
Machine-readable summaries are in `doc/wor227_cpu_results_20261209/`.
XD source and output: `/work/mizutaniks/wor227/fld_3d_layout_20261209/`.
The fixed paper source, saved restart files, and production jobs were not
modified.
