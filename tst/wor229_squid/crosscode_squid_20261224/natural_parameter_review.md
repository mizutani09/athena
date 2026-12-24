# SQUID cross-code input adjustment, 2026-12-24

The first connected-mesh weak pilot used one allocation per node count. Its
full-process wall times, SHA values, and completion checks are in
`weak_runs_summary.csv`, `weak_allocation_summary.csv`, and
`weak_metadata_validation.csv`. All 14 attempted code/size runs completed at
the requested time and produced final output. Full-field diagnostics have
been computed only for the one-node run so far. Single-run ratios are
diagnostic, not median/IQR estimates.

The 32³ block/grid selection came from a fixed 256³ strong-scaling pilot.
For weak scaling with 64 ranks/node and 64³ cells/rank, one 64³ block/grid per
rank is a natural common layout for Athena++, MPI-AMRVAC, and CASTRO. The
comparison-only series `natural_n{1,2,4,8}` changes only input files:

| Code | Parameter | Previous | New | Reason |
| --- | --- | ---: | ---: | --- |
| Athena++ | meshblock `nx1,2,3` | 32³ | 64³ | one block/rank |
| MPI-AMRVAC | `block_nx1,2,3` | 32³ | 64³ | one block/rank; native DAT retained |
| CASTRO | `amr.max_grid_size` | 32 | 64 | one grid/rank |
| CASTRO | `castro.init_shrink` | 0.1 | 1.0 | restore CASTRO 24.12 source default (`Source/driver/_cpp_parameters:323`) |
| CASTRO | `castro.sum_interval` | 1 | -1 | restore source default (`Source/driver/_cpp_parameters:634`); avoid a global diagnostic reduction each step |
| RAMSES | input | unchanged | unchanged | uniform cubic root grid is already natural |

The common physical state, domain dimensions, cell width, opacity, boundary
conditions, output times, and CFL are unchanged. CASTRO's radiation tolerance
remains at 1e-11 for this first input-only A/B, so any improvement from the
new series is not a tolerance relaxation. Changing `init_shrink` can alter
the number of time steps and the numerical error, so the new series needs its
own field validation before comparing timing. The source and binaries are
not rebuilt for these input changes. RAMSES's existing comparison-only wave
initializer patch from the first weak pilot is still used for its 1/8-node
pair, with hashes in the remote build receipt.

The n1 gate is SQUID job `1953881.sqd`. If it passes field checks, continue
with n2/n4/n8 in separate allocations and repeat the successful conditions
before drawing median/IQR scaling conclusions. No prior valid slow run is
removed from the first series.

Separately, `1952661.sqd` in `paper_port_20261224` scans all rank records of
WOR-229's 140 completed trio allocations. At 19:09 JST its resumed CSV had
367 lines versus 364 at 19:05; it was progressing through 64-node receipts,
not frozen. It held about 1.5 GB in the scheduler and has an 18-hour wall
limit. Its one-process file-by-file scan is metadata/I/O heavy. No change to
that job is needed on present evidence.
