# WOR-201 — matched 3-D MHD versus MHD+grey-FLD cost (2026-12-04)

## Result and scope

On XD2000 M-test-a, the short matched **table-EOS** 3-D magnetized periodic
box costs **6.28× at one rank and 5.80× at eight ranks** when grey FLD with
the production opacity table is enabled. These are ratios of the median of
three interleaved repetitions. Both variants take exactly 15 measured steps
of `dt=1e-5` after one warm-up step, so the per-step and equal-physical-time
ratios coincide for this *forced-timestep* benchmark. These numbers do not
predict the timestep history or total cost of a collapsing core.

| MPI ranks / cells | Variant | s / step, median [min, max] | µs / cell update | s / same `1.5e-4` code-time | Steps; mean dt | Newton / FGMRES per 15 steps | Implicit solve / all timed FLD phases | Peak RSS / rank |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| 1 / 64³ | MHD | 0.4645 [0.4571, 0.4708] | 1.772 | 6.968 | 15; 1e-5 | — / — | — | 291 MiB |
| 1 / 64³ | MHD+FLD | 2.9150 [2.8688, 2.9169] | 11.120 | 43.725 | 15; 1e-5 | 15 / 93 (15 calls) | 69.51% / 72.89% | 704 MiB |
| 8 / 8×64³ | MHD | 0.5710 [0.5685, 0.5884] | 0.2723 | 8.566 | 15; 1e-5 | — / — | — | 366 MiB |
| 8 / 8×64³ | MHD+FLD | 3.3128 [3.3095, 3.3214] | 1.5797 | 49.692 | 15; 1e-5 | 15 / 94 (15 calls) | 70.88% / 74.08% | 776 MiB |

The corresponding same-interval node-hours are 0.00194/0.01215 at one rank
and 0.00238/0.01380 at eight ranks (MHD/MHD+FLD). The per-rank peak RSS
ratios are 2.42× and 2.12×. At eight ranks, the **sum of rank-local peak
RSS** is 2.65 versus 5.87 GiB, an upper-bound proxy rather than a
simultaneous node-memory peak. The cost ratios across repetitions are obtained
from the medians of each variant; pairwise or cross-run extrema are not used.

All 15 timed FLD steps in each run had strict Newton `converged`, one Newton
iteration and one FGMRES call per step. Mean FGMRES iterations/call were 6.20
and 6.27 for one/eight ranks. The largest recomputed true Schur relative
residuals were `9.993e-9` and `9.844e-9`, below the `1e-8` target. The
largest normalized nonlinear maximum residuals were `1.798e-11` and
`1.732e-11`. There were zero non-strict FGMRES accepts, nonlinear failures,
or retries in the completed timed windows.

## Exact comparison conditions

Job **355130**, M-test-a node `cna017`, completed in 09:02. The same source
commit `bb908fa7a94ba041e71872a27f9c908456725c77` was built twice on
that node with oneAPI `icpx`/`mpiicpx`, MPI, HDF5, double precision, `-b`,
general `eos_table`, and identical `-qno-openmp-simd` override. The variants
select `--flux=hlld` versus `--flux=hlld_fld -nrmgfld`; the radiation-aware
flux is part of the FLD physics. Both use VL2/PLM, CFL 0.3, a shared user
`dt=1e-5` cap, Cartesian periodic 3-D grid, one 64³ MeshBlock per MPI rank,
one core per rank, and one node. Eight ranks tile a 2×2×2 domain. Both use
the same smooth density/temperature/velocity profiles and uniform nonzero
divergence-free B=(√3,1,0). The EOS input is the Tomida 2015 material table;
FLD additionally reads the Semenov 2003 opacity table. Table/input/PGen
SHA256, complete build configuration, module list and all rank logs are under
[`wor201_results_20261204`](./wor201_results_20261204/).

Gravity, AMR, cooling and long physical evolution are disabled. MHD-only
evolves gas and magnetic fields; MHD+FLD additionally evolves radiation
energy, applies radiation force and gas–radiation exchange/diffusion, and
looks up opacity. Its future gas state is therefore physically different.
MHD-only has no meaningful opacity lookup. The two start from matched gas
and B profiles, but this is an A/B compute-cost experiment, not identical
physics or a matched collapse trajectory. The forced equal timestep controls
cell-step cost; it intentionally suppresses any radiation-induced CFL or
adaptive-timestep difference. A pilot at `dt=1e-4` failed the unmodified
native FGMRES criterion (`300` iterations, `2.66e-8` true relative residual
against `1e-8`), so both variants were reduced to `1e-5` without relaxing
the solver criterion. That failed pilot is not included in the ratios.

One initialization output may be written by Athena++, but the timer excludes
the first warm-up step and setup; the repeated output intervals are set
beyond the 16-step run and final output is suppressed. `wall/step` is the
maximum rank timer wall for the 15-step window divided by 15, with three
interleaved repetitions per variant and rank count. `µs/cell update` divides
that wall by 15×active cells. RSS comes from rank-local `/usr/bin/time` and
includes program setup and table loading. XD's scheduler explicitly ignores
`--exclusive` for a one-node request, so this is a **shared-node** benchmark;
the min–max intervals above expose observed node-load variation. The code's
phase timer includes `fld_prepare`, `fld_solve`, `fld_sync`, `fld_finish`.
`fld_solve` alone is the implicit-solver fraction; other radiation work inside
the explicit integrator is *not* included in the all-FLD-phase percentage.
EOS and opacity lookup do not have isolated sub-timers, so no standalone
table-lookup fraction is claimed.

## Relation to existing measurements and publication status

The earlier 64³ table-free MHD/MHD+FLD direct comparison in WOR-183, XD job
350599, gave **4.59073×** at one rank, 0.122868 versus 0.564054 s/step.
It is useful context, but has gamma-law EOS, no opacity table and a different
source/build/solver configuration. WOR-187's 1/5/10/20-node weak-scaling FLD
data compare **nonmagnetic HD+FLD** with MHD, so their apparent FLD/MHD
ratio is not the incremental cost asked here. Historical collapse and
convection FLD runs lack a matched MHD-only trajectory; the collapse PGen
requires NR-FLD at compile time. Making a genuine collapse A/B would require
a separate PGen/initial-state/restart protocol and validation, beyond this
short source-frozen cost measurement. See the
[`existing-data audit`](./wor201_existing_data_audit_20261204.md).

WOR-202 currently recommends **no convergence-code change** for the frozen
publication candidate, but its issue is still open. If a convergence patch
is later adopted, recompute these publication values using that source.
Neither the table-free 4.59× nor the present 6.28×/5.80× should be described
as a universal FLD overhead. This short box does not measure multi-node
scaling or full collapse cost. The existing weak-scaling figure remains a
separate scaling result with different physics.

## Reproduce and archive

The Slurm runner is
[`run_wor201_table_mhd_matched_xd_20261204.sbatch`](./run_wor201_table_mhd_matched_xd_20261204.sbatch).
The analysis is
[`summarize_wor201_matched.py`](./summarize_wor201_matched.py); from the
repository root run
`python3 tst/nrfld_validation/summarize_wor201_matched.py tst/nrfld_validation/wor201_results_20261204`.
[`summary.json`](./wor201_results_20261204/summary.json) contains medians and
ranges, [`raw_runs.json`](./wor201_results_20261204/raw_runs.json) contains
each run, and [`raw/`](./wor201_results_20261204/raw/) contains stdout,
stderr, resource lines and rank timers. The full transient HDF initialization
files and binaries remain in XD scratch at
`/work/mizutaniks/wor201/table_355130`; they are not needed to regenerate
the timing table. A successful M-debug pilot, job 355128, gave 6.19×/5.77×
at one/eight ranks and is a separate sanity check, not pooled with M-test-a.

## Paper-ready wording

**Methods:** “We measured the additional cost of grey FLD in a three-dimensional
periodic, magnetized 64³-cell-per-rank benchmark with identical gas and
magnetic initial data, table material EOS, CFL, MPI layout, compiler flags and
output policy. The FLD build additionally used a tabulated opacity and native
Newton–FGMRES+multigrid. Each variant advanced 16 fixed steps of 10⁻⁵ code
time units; we excluded the first step and report the median of three
interleaved runs on an XD2000 node.”

**Table caption:** “Matched short-window cost of adding grey FLD to MHD on
XD2000 (M-test-a, one shared node). Times are rank-maximum wall clocks for 15
post-warm-up steps; cell-update time uses the active 64³ cells per rank. Both
variants advance the same 1.5×10⁻⁴ code-time interval. FLD uses table
opacity and a radiation-aware HLLD flux; gas/radiation solutions therefore
evolve differently. Peak memory is rank-local RSS including initialization.
The ‘implicit’ percentage counts FLD solve only and excludes radiation work
inside the explicit integrator.”

**Results:** “For this table-EOS sample, enabling grey FLD raised wall time
by 6.28× at one rank and 5.80× at eight ranks. The timed implicit solve
accounted for 69.5–70.9% of MHD+FLD wall time. All timed steps passed the
strict nonlinear and recomputed true linear residual criteria.”

A compact **table is preferred to a figure** for this two-rank-count A/B;
a scaling plot would imply a multi-node claim this experiment does not test.
