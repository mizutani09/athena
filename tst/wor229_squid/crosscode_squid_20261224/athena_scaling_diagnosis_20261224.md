# Athena++ weak-scaling timing diagnosis, 2026-12-24

The first cross-code oblique-wave pilot gave an apparent 1→8-node weak
efficiency of 60.71/80.91 = 75.03% from complete process wall time. The
earlier WOR-229 publication-source MHD+FLD benchmark gave 96.08% at 8 nodes
and 93.73% at 64 nodes, but used 90 timed steps, one 64³ MeshBlock/rank, a
different physical problem, and synchronized complete-step wall time. The
cross-code pilot used only 19 total steps (18 after warmup), eight 32³
MeshBlocks/rank, and wrote initial/final HDF5 fields.

## Controlled diagnostic

SQUID job `1953916.sqd` ran four Athena++ cases in one 8-node allocation,
using the same pinned binary SHA-256
`217d3c091bcc8a20e7e32b7b6678ea418179e7ea2b1b6a1a693b1533cf92cd81`.
The physical inputs were unchanged. `<performance>` was enabled with one
warmup step. `noout` omitted the large HDF5 output sections but retained the
small history output. Run order: n1 full, n8 full, n8 noout, n1 noout. All
four runs exited 0, wrote 64/512 rank timing records as applicable, and
recorded 18 timed steps/rank. Each timed window starts with an MPI barrier;
the table uses the maximum across ranks.

| Case | Process wall (s) | 18-step max-rank wall (s) | Timed s/step | Outside timed window (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 node, HDF5 | 60.24 | 45.7124 | 2.53958 | 14.5276 |
| 8 nodes, HDF5 | 77.88 | 46.4421 | 2.58012 | 31.4379 |
| 8 nodes, no large HDF5 | 53.82 | 46.4387 | 2.57993 | 7.3813 |
| 1 node, no large HDF5 | 55.55 | 45.7452 | 2.54140 | 9.8048 |

The timed complete-step weak efficiency is **2.53958/2.58012 = 98.43%**
with HDF5 enabled; without large HDF5 it is 98.51%. The initial apparent
75% therefore does not describe step-time scaling. In this same allocation,
omitting large HDF5 reduced process wall by 4.69 s at 1 node and 24.06 s at
8 nodes. The large field output occupied 2.6 GB and 21 GB respectively.
Final output occurs after `performance.Write()` in `src/main.cpp`, outside
the timed step window. The fixed startup/output work has much greater weight
in a 19-step pilot than in the earlier 90-step publication benchmark.

Rank 0's 18-step FLD solve time was 35.0454 s at 1 node and 35.7728 s at
8 nodes (97.97% weak efficiency). Explicit integration was 9.3276 and
9.2996 s. No sustained solver-scaling regression is indicated by this
one-allocation diagnostic. It does not replace the 20-allocation publication
series; repeated runs would be needed to estimate variation for this
oblique-wave problem.

Athena++'s terminal `cpu time used` is computed with `clock()` in
`src/main.cpp`, so it is process CPU time and cannot substitute for wall
time. The source's `PerformanceTimer` uses `MPI_Wtime()` and a barrier before
the timed window. Raw records and host layout are under
`/sqfs/work/K2513/u6c645/wor229_20261210/crosscode_squid_20261224/athena_wall_diagnostic/0:1953916.sqd/`.
Regenerate with `qsub diagnose_athena_wall.pbs`; the result summary is
`athena_wall_diagnostic_summary.csv`.
