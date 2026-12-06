# NR-FLD interface-mode flag hoist

## Publication disposition (2026-12-06)

The candidate documented below was merged by PR #12 as source commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src/` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`. PR #13 then
re-measured the fixed code and merged the new Figure 11, matched cost
table and run records as `2b34bd22424e1072c40e3ee734f3f3378bfb6172`
without a further `src/` change. See the
[post-merge performance campaign](../postmerge_performance_20261206/README.md).
The pre-fix Figure/Table in closed historical PR #11 are not the
publication measurements. The candidate-stage wording below is
retained to preserve the original A/B experiment's chronology.

## Scope and source identity

This is a source-level candidate based on pinned commit
`c1601bde19c4589ff4ab406f324e75686f24ef56`. It is separate from the
frozen-source Figure 11 and Table 1 campaign in Draft PR #11. No solver
algorithm, convergence tolerance, physical parameter or default flag value
is changed here. The paper measurements and their source tree remain fixed.

## Change

The final source evaluated `NRFLDPrototype::CenteredFaceTrial()` in the
inner cell/face loops of nonlinear coefficients, residuals and Schur matvec.
It evaluated `NRFLDPrototype::SeriesResistance()` for every face opacity.
These predicates traverse environment-backed mode flags. In the ideal-gas
legacy case both return false for every cell, but their repeated evaluation
made the implicit solver about six times slower than the old ideal-gas code.

This patch evaluates the two predicates once at the entry to each affected
solver operation and passes the centered-face result into the existing face
term helper. The branch body and arithmetic are unchanged. The option is
still evaluated afresh on every operation, so mode selection made before a
later Newton solve is honored. The current runtime retry changes only
`TangentialOverride()`, which neither predicate reads; it does not change
these values while a solver operation is running. The AMR default and
explicit centered-face/series-resistance paths remain available.

## Same-node ideal-gas performance and fields

XD2000 job 356988 used the same old ideal-gas PGen/input, `mpiicpx` release
flags, one rank, core binding, fixed `dt=1e-4`, one warm-up step and 15 timed
steps. The pinned binary and candidate binary ran alternately three times
on the same M-debug node. Because the node is shared, this is a paired
performance comparison, not a claim of exclusive-node absolute speed.

| Binary | Wall s/step, median | Implicit FLD s/step, median | Peak RSS/rank, observed range |
| :--- | ---: | ---: | ---: |
| Pinned final source | 2.100896 | 1.751637 | 711.6–715.6 MiB |
| Flag-hoisted candidate | 0.598078 | 0.253563 | 709.7–711.8 MiB |

The candidate reduced the paired median wall time by 3.51× and the
implicit phase by 6.91× under this node load. Its implicit time is close
to the old-source same-input 0.253 s/step measured previously. All six
runs completed 15 converged Newton updates and 106 measured FGMRES
iterations; maximum true linear residual was `3.905e-9`, with no backup.
The final fluid and magnetic HDF5 datasets were bitwise equal in all three
A/B pairs. Independent job 356990 wrote the `Er` and `egas` user fields at
cycle 16; both fields and coordinates were also bitwise equal.

## Optional AMR modes

Job 356989 built baseline and candidate from the same pinned source plus
this patch, using the static Test-C AMR problem. With no explicit interface
flag overrides, the supported multilevel default selects the conservative
path, centered face off and series resistance on. Both binaries converged
for two steps with FGMRES counts `[6, 6]`, the same true residuals, and
bitwise identical final HDF5 datasets including radiation energy.

The first attempt to enable the centered-face option used the flag reserved
for the protostellar problem and was rejected at startup by the existing
configuration guard. This failed input is archived and excluded from the
comparison. Retry job 356993 used the supported Test-C flag,
`ATHENA_NRFLD_CENTERED_FACE_TRIAL=1`, with shared coefficients, series
resistance and assembled Jv. Both binaries completed two steps with
FGMRES counts `[6, 6]`, true linear residual below `4.11e-9`, and bitwise
identical final HDF5 datasets. Thus the optimized path retains the tested
centered-face and series-resistance functionality.

## Matched ideal-gas cost

Job 356992 measured final-source MHD against corrected MHD+FLD on the same
M-debug node, one and eight ranks, three runs each. The candidates share
the ideal-gas state, timestep, core binding and 15-step window.

| Ranks | MHD s/step | Corrected MHD+FLD s/step | Ratio |
| ---: | ---: | ---: | ---: |
| 1 | 0.110250 | 0.582932 | 5.287× |
| 8 | 0.127353 | 0.789337 | 6.198× |

All 12 runs passed the numerical and timing validator. These are new
shared-node measurements of the candidate, separate from the frozen-source
material-EOS Table 1. Direct same-node eight-rank A/B job 356995 measured
the frozen and corrected FLD binaries three times each: median wall time
fell **2.120556→0.792437 s/step (2.68×)** and mean-rank implicit time
fell **1.745357→0.422380 s/step**. Every run had 91 measured FGMRES
iterations and strict true linear convergence. The corrected eight-rank
implicit time remains above the one-rank 0.254 s/step because the parallel
configuration has additional rank communication and waiting; this test
does not attribute that difference to a source-level defect.

## Reproducibility

The Slurm scripts, analysis scripts, JSON/CSV reductions,
module/build/binary hashes, placement and logs are in this directory.
To replay the build jobs against the pinned source, generate the patch
from this branch with
`git diff c1601bde19c4589ff4ab406f324e75686f24ef56 HEAD -- src > source.patch`
and upload it beside the Slurm scripts. The exact patch applied in the
completed jobs remains on XD2000; its SHA-256 is recorded in each job's
`inputs.sha256`.
`raw_amr_attempt_356989.tar.gz` retains the failed flag selection and the
valid default-AMR A/B. `raw_amr_centered_356993.tar.gz` contains the
successful centered-face A/B and final fields. `raw_rad_356990.tar.gz`
contains the final radiation/gas-energy fields. The full ideal-gas fluid
HDF5 snapshots and build trees remain under
`/work/mizutaniks/fld_flag_hoist_20261206/` on XD2000; the local ideal
archive keeps logs and hashes without duplicating large HDF5 files.
The remote full ideal A/B field archive is
`raw_ideal_356988.tar.gz` (SHA-256
`6ac99f6fea2232987e21416571561f10cd643a4aace9868607d7531d49541d65`).

Adopting this code in the paper branch would require a new performance
campaign and updated figure. The existing Figure 11 and Table 1 continue
to describe the specified immutable source.
