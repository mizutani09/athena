# FLD paper performance remeasurement after interface-flag merge

## Fixed code and machine

The source is merge commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`
(`HEAD:src` = `62db17d416cd7f2e733b134d95f939a7c33746cf`). The
independent worktree and the XD2000 source copy were checked against the
462-file `src.sha256` inventory. No solver source or default was changed
for this campaign. All numbers below are from the post-merge build.

XD2000 compute nodes have two Intel Xeon CPU Max 9480 sockets with 56
physical cores each. The runs use one MPI rank per physical core,
`--cpu-bind=cores`, `OMP_NUM_THREADS=1`, `--hint=nomultithread`, double
precision, Intel oneAPI compiler 2025.1.1 and MPI 2021.15. Weak and
matched jobs reserve two nodes for the one-active-node/1-rank cases under
the M-test-a exclusive allocation rule; all tested ranks are placed on
one of those nodes. Job records retain the actual placement and module
list. The ordinary ideal-gas builds use
`mpiicpx -O3 -std=c++11 -ipo -xhost -qopenmp-simd`.

The material-EOS comparison uses the historical WOR-201
`nrfld_performance_table.cpp` PGen from `bb908fa7`, copied only into
isolated build directories. The fixed solver source remains identical.
Both branches of this comparison use
`-O3 -std=c++11 -ipo -xhost -qno-openmp-simd`: the historical table-EOS
error path requires the same no-SIMD flag in both builds. The PGen and
input are saved in `table_overlay/`; the asset, input and binary SHA-256
values, module list and logs are saved in
`analysis/raw_table_overlay_357006_357015.tar.gz`.

## Numerical and timing gates

The short release-build pilot (Slurm 357005) completed for HD, MHD and
MHD+FLD. The FLD run used ordinary Newton–FGMRES with one MG V-cycle per
FGMRES iteration. All measured Newton calls converged after one
iteration, with true FGMRES relative residual at or below the `1e-8`
target and no backup or relaxed acceptance. Its peak 1-rank RSS values
were 227, 296 and 757 MB for HD, MHD and MHD+FLD, respectively. These
short process times are not used as paper performance values.

An output-enabled MHD+FLD pilot (357007) confirmed finite field values
and positive density, pressure and radiation energy after four steps.
The periodic mass drift was `6.03e-15`; gas plus radiation energy drift
was `-1.93e-10`. A separate no-HDF5 run confirmed that the weak timing
setting `output2/dcycle=-1` emits no field file. Full pilot field files
remain on XD; the validation result is in `field_validation_357007.json`.

Each production execution is a new MPI launch. Timing uses the maximum
per-rank `performance_rank*.json` wall interval after one warm-up step;
initialization and final output are excluded. Peak RSS is the maximum
`/usr/bin/time` value over ranks. The three repeats are summarized by
their median, with observed min–max shown in Figure 11. All compared
variants use the same timing convention. Runs failing convergence,
residual, timestep, cell-count, completion, or record-count checks are
excluded by the analysis scripts and recorded as invalid.

## Matched material-EOS cost (WOR-201)

Both variants start from the same gas and magnetic field, use the same
64³ cells/rank, material-EOS table, physical parameters, MPI placement,
and fixed `dt=1e-5`; the FLD variant additionally carries the radiation
field and opacity table. Each valid repeat advances 15 measured steps,
or `1.5e-4` in code time. All 12 production runs in job 357015 passed
the numerical and log checks. The table shows medians of three repeats;
RSS is the maximum over repeats and ranks.

| MPI ranks | MHD s/step | MHD+FLD s/step | Cost ratio | Peak RSS MHD / MHD+FLD (MiB/rank) | FLD solve share |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.438 | 1.211 | 2.77 | 293 / 705 | 32.1% |
| 8 | 0.516 | 1.400 | 2.71 | 366 / 776 | 38.6% |

For the same `1.5e-4` physical time, the measured-window wall times are
6.57 versus 18.17 seconds at 1 rank and 7.74 versus 21.00 seconds at
8 ranks. The material-EOS MHD baseline is relatively costly, so this
ratio must not be transferred to an ideal-gas workload. The matched
ideal-gas control is scheduled separately.

## Weak scaling (WOR-187)

The periodic, repeated-unit-cell ideal-gas problem holds cell width,
local sinusoidal physical state, 64³ cells/rank, fixed `dt=1e-4`, and
strict `1e-8` nonlinear/FGMRES targets constant as the domain grows.
Runs use 112 ranks per active node and one 64³ MeshBlock per rank. HD,
MHD and MHD+FLD are measured at 1, 5, 10 and 20 active nodes, with
three 30-step windows at each point. The source input and job scripts
are included here. **The multi-node jobs remain queued/running; Figure
11 and the final weak-scaling conclusions are pending.**

The first 1-node job 357008 completed with all nine windows valid. Its
median wall times are 0.0677, 0.1689 and 1.1854 s/step for HD, MHD and
MHD+FLD. Corresponding throughputs are 3.870, 1.552 and 0.221 million
zone updates/s/rank. The FLD windows each took 30 Newton iterations and
300 FGMRES iterations over 30 measured steps; the inferred count is one
MG V-cycle per FGMRES iteration. Their mean implicit-solve time share is
58.8%. These are provisional 1-node observations, not a complete
scaling result.

## Context and limits

Stone et al. (2020, Section 3.6.3 and Figure 33) report Athena++ HD/MHD
throughput and weak scaling for a different blast workload on Cray XC50.
Tomida & Stone (2023) analyze an elliptic self-gravity multigrid solve;
its timing is not a prediction for coupled nonlinear FLD. The present
Figure 11 is an internal HD/MHD/FLD comparison on XD2000, with identical
mesh layout and timing treatment. It supersedes the older, nonmagnetic
HD+FLD draft figure only after all post-merge runs pass the checks.

References: [Stone et al. (2020)](https://arxiv.org/abs/2005.06651),
[Tomida & Stone (2023)](https://arxiv.org/abs/2302.13903).
