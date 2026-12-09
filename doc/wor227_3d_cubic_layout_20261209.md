# WOR-227: 3-D cubic NR-FLD CPU layout gate (2026-12-09)

## Workload and reason for the switch

Mach 2/5 radiative shocks exercise the FLD solver but are quasi-1D: x2 and
x3 each contain only one MeshBlock. The new primary CPU workload is the
existing `nrfld_lis_performance_ideal_64` coupled HD+FLD problem. Its
density, pressure, temperature-dependent radiation energy, and
density-dependent opacity vary in all three coordinates. It uses periodic
3-D boundaries, native FGMRES+MG, ideal EOS, and no external table or solver
library. This is a useful structured 3-D solver benchmark, not a substitute
for a physical shock or AMR acceptance test. A 3-D shock tube would still
have essentially 1-D initial physics, so it is a later boundary-condition
gate rather than the primary communication benchmark.

The source is the pinned publication computation commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src/` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`, copied into an isolated
XD directory. Build job `360357` used Intel 2024.0, Intel MPI 2021.13,
parallel HDF5 1.14.5, `-O3`, and produced binary SHA-256
`0145c278b803bc3366f1358b1adfdf229c1151b07f653bcfb1ce48233a14b134`.
The original input SHA-256 is
`1861f92df05ac530248fe06a9c20e25faf2c0836a5406c2e7c7e181b029f5cbb`.
The effective template removes only the HDF5 output block to keep these
short runs small; SHA-256
`0466a2b32c2ba12a5947f0a3e6a6155dedcf7bc5f2bd05962553ff7e74d2b697`.
All physics, mesh, solver, step and output overrides are recorded in each
job's `runtime.args` and `manifest.txt`. Runs used one XD `M-debug` node,
64 MPI ranks, one thread per rank, 96 GiB Slurm memory request, and no
changes to production sources, restart files or running jobs.

## Layout and convergence pilots

| Job | Layout | Global cells | Time step | Cycles | Result |
| --- | --- | ---: | ---: | ---: | --- |
| `360358` | 16³ cells/block × 4³ blocks, 64 ranks | 64³ | 1e-4 | 3 | Passed |
| `360359` | 32³ × 4³, 64 ranks | 128³ | 5e-5 | 3 | Passed |
| `360360` | 64³ × 4³, 64 ranks | 256³ | 2.5e-5 | 3 requested | Cycle 3 FGMRES stopped at 300 iterations, relative residual 1.68747e-8 versus target 1e-8. |
| `360361` | same, restart 20/max 400 | 256³ | 2.5e-5 | 3 requested | Same plateau, 1.68700e-8; stopped under strict policy. |
| `360362` | same, original restart 10/max 300 | 256³ | 1e-5 | 3 | Passed |
| `360366` | same | 256³ | 1e-5 | 12 | Passed: all 12 Newton solves converged, 12 FGMRES calls/91 iterations. |
| `360368` | 16³ × 8³, 64 ranks (8 blocks/rank) | 128³ | 5e-5 | 12 | Passed: 12 FGMRES calls/88 iterations. |

The two failures are solver convergence limits for that time step, not a
queue, memory, or MPI crash. The 1e-5 time step is a measured, strict
working configuration for the 64³ block benchmark. Do not compare the
performance of different resolutions or time steps as a speedup.

## MG-only communication and peer topology

The first diagnostic source `74b31017f` (`src/` tree
`cb658bea14f16156309f7e16e0741e564d29d366`) was built in job `360369`
(binary SHA-256
`cf276279ef0fbd0d608394a96b85e82e9197f4fbfd66050af95c95fd64b7580e`).
It ran jobs `360370` (64³ × 4³) and `360371` (16³ × 8³). An extended
diagnostic source `ee920118df3036b581156e22cbf0f4a89f8c5033`
(`src/` tree `2a3f45bb297d5d08ee430a617bd78c77ef172827`) was built
in job `360372` (binary SHA-256
`0b7d356445d54dc11f822e3a377644b91204dc05204741f0ddb479f153db04bb`).
It ran jobs `360373`, `360374`, and `360376` for the three layouts below.
The diagnostic source adds counters only; job `360373`'s 64³ history is
byte-identical to the fixed-source job `360362` at the same input and cycle
limit. These runs are **not timing measurements**.

| Three-cycle layout (64 ranks) | Median MG Isends/rank | Mean sent bytes/message | Remote block-neighbor edges/rank | Distinct peer ranks | Max edges to one peer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64³ × 4³, 1 block/rank | 39,390 | 1,819 | 26 | 26 | 1 |
| 16³ × 8³, 8 blocks/rank | 153,368 | 145 | 152 | 26 | 16 |
| 32³ × 8³, 8 blocks/rank | 191,824 | 409 | 152 | 26 | 16 |

In these short runs every all-process asynchronous send/receive was an MG
boundary or coefficient operation. The 1-block/rank layout has **exactly
one static edge per peer**, so H92's rank-pair aggregation cannot combine
different block messages there. With 8 blocks/rank, 152 edges to 26 peers
give a topology-only average upper bound of 5.85 edges/peer. The maximum is
16 edges to one peer. This is *not* a measured per-exchange aggregation
factor; messages at different MG levels, quantities or colors cannot
necessarily be batched. Probe/test counts vary by rank and do not alone
establish MPI wall-time cost.

## Same-node block-layout comparison at fixed global 256³

Job `360378` alternated the same binary and input on one `M-debug` node:
A1/B1/B2/A2 = 64³ × 4³ / 32³ × 8³ / 32³ × 8³ / 64³ × 4³. Each run used
64 ranks, `dt=1e-5`, 12 cycles, FGMRES restart 10/max 300, and one warmup
cycle. The node snapshots recorded only this 64-rank job in all arms.
Every arm had 12 converged Newton solves and the identical sequence of
12 FGMRES calls/91 iterations. The same-run A histories are byte-identical;
the two B histories are likewise byte-identical. A versus B differs only
near roundoff in the meaningful global mass and energy values (maximum
absolute differences across history: mass 5.92e-12, total energy 1.09e-11,
gas energy 4.76e-11, radiation energy 1.45e-14); tiny transverse momentum
has large relative differences because its reference is near zero.

| Arm | Max-rank FLD solve time for 11 measured cycles | Max-rank total wall time |
| --- | ---: | ---: |
| A1 (64³ blocks) | 5.802 s | 8.761 s |
| B1 (32³ blocks) | 7.328 s | 10.415 s |
| B2 (32³ blocks) | 7.446 s | 10.649 s |
| A2 (64³ blocks) | 5.767 s | 8.827 s |

The median B/A FLD solve ratio is **1.277**: splitting the same 256³ grid
into eight 32³ blocks per rank was 27.7% slower in this same-node sample,
with no other job in the before/after snapshots. This is one allocation;
repeatability across allocations has not been established.
This is a layout comparison, not an H92 optimization A/B. It supports
64³ blocks as the primary fast-running 3-D CPU baseline. H16/H73 rank
aggregation remains a possible experiment only for the multi-block
configuration; it cannot improve the primary 1-block/rank baseline by
reducing the number of messages to a peer.

## Next implementation gate

Use the 64³ × 4³ baseline to locate CPU cost in the MG smoother, local
boundary handling and Schur application. A future CPU-only, opt-in H16/H73
prototype should first prove an actual per-epoch peer aggregation factor
on the 8-block/rank layout, then pass uniform 3-D, shock boundary,
AMR/regrid/restart and 1-/2-rank correctness gates before timing. Do not
copy the donor's OpenACC fused transport into the CPU task list. Existing
WOR-183/187 CPU optimization history should be checked before duplicating
smoother or storage work already incorporated in the fixed source.

Runners and derived JSON are in `tst/wor227_cpu_mg/` and
`doc/wor227_cpu_results_20261209/`. Raw manifests, MPI logs, per-rank
timings and histories stay in independent local receipt
`/home/kosuke/simulation/athena-wor227-results-20261209/fld_3d_layout_20261209/`
and XD directory `/work/mizutaniks/wor227/fld_3d_layout_20261209/`.
