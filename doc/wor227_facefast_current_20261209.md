# WOR-227: current-source centered-face fast-path trial (2026-12-09)

## Source and scope

Baseline is paper computation commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src/` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`. The isolated trial changes
only `src/linear_solver/schur_athena_system.cpp` in the centered-face Schur
matrix action. Ordinary interior/same-level faces use the original direct
`Real` face difference, while coarse/fine faces still call
`CenteredInterfaceFaceTerm`. The accumulation order and operator values
are preserved in the tested cases. Trial source commit `3354d42a1`, `src/`
tree `63da445308851ebb246c56d8ea9058ab9b3ccad3`; full branch
`codex/wor227-facefast-current-trial-20261209` adds only runners and analysis.

The previous `wor183_matvecfacefast_candidate.patch` gave a substantial
collapse improvement on a *different frozen source*. It was a design
reference, not a directly applied patch. This trial tests whether the same
idea still helps the current Schur implementation. It is restricted to the
opt-in Test C centered-face path. The standard 3-D periodic ideal-gas
performance problem does not activate this path.

## Short AMR numerical gates

XD build job `360641` used Intel 2024.0, Intel MPI 2021.13, parallel HDF5
1.14.5 and `-O3`, with a separate source copy per binary. Baseline SHA-256:
`e9d52d0afe3b1e06a44c2d4886bf31a2ed492633c552e76953a333c0d6ab2446`.
Trial SHA-256:
`28f5ee3ac8481cd397b9be8382c919d82f4d015ecb77e90661b10ed6571c7949`.
The original static-AMR input SHA-256 is
`56697b79114116eab85a05ffb6d21558fa548ffd14a6e92a5a35cc864c56e08d`.
Runtime overrides and all five `ATHENA_NRFLD_*` flags are in the job receipt.
Test C requires `ATHENA_NRFLD_CENTERED_FACE_TRIAL=1` and
`ATHENA_NRFLD_CONSERVATIVE_DIFFERENCE_JV=0`. A first attempt, job `360643`,
used a protostar-only centered-face flag and stopped at the expected
configuration guard before any physics; it is not a numerical/timing result.

Corrected job `360652` alternated baseline/trial/trial/baseline on one
`M-test-a` node, with two cases:

| Case | Ranks | Cycles | Geometry | Newton / FGMRES |
| --- | ---: | ---: | --- | --- |
| Original Test C static AMR | 2 | 4 | 32×8×8 root, 8³ blocks, x1 slab refinement | 4 converged, 4 calls/25 iterations in every arm |
| 3-D varying Test C static AMR | 8 | 10 | 32³ root, 16³ blocks, x1 slab refinement; transverse amplitude 0.02 | 10 converged, 10 calls/50 iterations in every arm |

In both cases all A1/B1/B2/A2 histories are equal at printed
precision. The final double-precision HDF datasets are elementwise identical
across all arms. Maximum true relative linear residuals are `7.73e-9`
(original) and `6.19e-10` (3-D varying). The same two co-scheduled jobs
were present in every before/after node snapshot. The short Athena++
`cpu time used` values were 0.277/0.281/0.285/0.284 seconds in the original
case and 3.664/3.684/3.861/3.680 seconds in the 3-D case. These windows
are too short for a performance adoption claim; no gain is apparent.

Job `360654` is a longer 100-cycle 3-D A/B with diagnostic verbosity off.
Its result will determine whether this current-source fast path is retained
as a CPU candidate. This trial does not replace the prior collapse-specific
result or establish performance on the full collapse application.

Raw receipts: XD `/work/mizutaniks/wor227/facefast_current_20261209/` and
local `/home/kosuke/simulation/athena-wor227-results-20261209/facefast_current_20261209/`.
The paper-fixed source, saved restarts, and production jobs were untouched.
