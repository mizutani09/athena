# FLD-disabled short regression against Princeton main (2026-12-04)

## Isolation and configuration

Independent disposable snapshots were archived from candidate
`2719d60f079ef089e6800902f7d9a6a9b8112765` and read-only
`upstream/main=1395e2f543f4368d448cb1a2cf92ba1f910e3416`.
`tst/nrfld_validation/run_wor117_nonfld_smoke.sh` configures clean builds
with FLD disabled and launches two MPI ranks. GNU `mpicxx -O3 -std=c++11`
was used. The HD build enabled HDF5; MHD and gravity did not. Every test
ended on its requested cycle limit and used the same effective input hash
on both sources. Outputs were kept in separate `/tmp/wor117-nofld-*`
directories; no production worktree or restart was touched.

| Gate | Build/input | Candidate vs upstream result |
| --- | --- | --- |
| 1D Sod HD, 256 cells / two 128-cell blocks, 5 cycles | `shock_tube`, MPI, HDF5; input SHA-256 `e710ed7087d6663b67fb1b319116f4536bbaaaaa63bd193e67eabd0998041a3c` | Both complete; HST byte-identical, SHA-256 `09e75860001a96e28f5b258f73156dfce3f2bb2697a403e79b0bff4bb05a3f7a`. Candidate/upstream binaries: `d5a891a35be914ddbf28cc04ec4393e9f3dd600cce4c657e444464c21f772c01` / `2acf79e85f59e43478bbd7b46d7617c3ada3cf1ddbe25707320e46453d3e4b78`. |
| 2D Orszag–Tang MHD with CT, 64² / four 32² blocks, 5 cycles | `orszag_tang`, `-b --flux=hlld`, MPI; input SHA-256 `9e8923288126d3f5732217443b529989e3624e476ac2c50ef59bfad0ec95d746` | Both complete. Initial VTK blocks byte-identical. Final single-precision VTK fields differ: normalized by the upstream field maximum, rho `4.95e-6`, pressure `9.55e-6`, velocity `4.92e-6`, cell-centered B `3.51e-6`; all finite. HST mass, kinetic/magnetic and total energies agree at the saved five-digit precision. Near-zero momentum columns differ by at most `2.78e-17` absolute. Candidate/upstream binaries: `e11f2314d81ea1cc8b381e9bb7169f04916e50115a29ee7dcff47f6ee8c89b88` / `ec80f23e93aab7eb64cf60dcf37e21c0dd6d04a2c662952174c7487d843f47ea`. This is a successful short smoke test, **not** bytewise non-regression of MHD fields. |
| 3D Jeans self-gravity, cubic cells 16×8×8 / two 8³ blocks, 2 cycles | `jeans --grav=mg`, MPI; input SHA-256 `86fe3eecd2f7ab8edf872ddd2bad85fca57cf85e0ef98c1bae6130e49dac2880` | Both complete; HST byte-identical, SHA-256 `f6f07eeae2cd876ca8e387e7045b9a8ac0516cf3fe2ecb9771b7a3ba26924cb9`. Candidate/upstream binaries: `6905e82c4b1f2cf2cf8228fe5b3348928c1962ab5e75b5dd64ffd3da6052eb90` / `6a5cfbbcc8fd538796683486e802900a7170fadedcfb944c3a112dc766b1ae15`. |

## Adaptive MHD/CT restart follow-up

`run_wor117_nonfld_amr_restart.sh` ran an independent FLD-disabled
two-rank adaptive MHD linear wave (128×64, 8×8 blocks, two AMR levels) for
10 cycles on both the frozen candidate and pinned upstream snapshot. Each
source also ran 5 cycles, wrote a restart, and continued to cycle 10. The
input SHA-256 was `a773fa21322445ab529a2b149a6e4a031286aa3b38e5ae7b7cff879de01e82ff`
for all four runs. Candidate/upstream binary SHA-256 values were
`0f1df751b147539135e9cdaf399d401f250fafbe6d5f4afe571f7e78f27620ef`
and `a8fd85f454e6519fcc79cdef1d96bed47e9ff2d36f627ef8369ce5c2b7d5cd8e`.
Cycle-5 restart SHA-256 values were
`3f3d303b4b8210aea4207c921e993b4c86420dd17d4cbdee0fd7c75a9b901e46`
and `c5e0cd4f462c8844d9e98ed70881cf5eeabba88945d16271579dbd53ca4e08ba`.
These are local runs, with no Slurm job IDs.

Within **each** source, restart and continuous execution had byte-identical
final VTK data for all 248 AMR blocks; physical history rows matched exactly
after removing the expected duplicate cycle-5 output row. Across the two
sources, the final AMR layout and coordinates matched. Density, pressure and
cell-centered magnetic field were identical at VTK precision; velocity
differed by at most `1.77e-10` absolute (`2.28e-4` of the very small velocity
field scale). The largest history-column absolute difference was `2.7e-14`.
All fields were finite. The machine-readable comparison and hash receipts
are in `wor117_nonfld_amr_restart_20261204/`; the raw temporary output was
kept separately under `/tmp/wor117-nofld-amr-restart-20261204-v2`.

The initial Orszag–Tang MHD state is identical, but its evolved fields differ,
so an
upstream patch affecting the common MHD path requires a focused HLLD/CT
review and a quantitative established regression (for example the standard
MHD linear-wave and field-loop tests). The new short AMR/restart test covers
one MHD configuration, not the full established convergence suite. These
runs do not cover OpenMP, other compilers or HDF5 output in the MHD
configuration.
The older `fld_upstream_readiness_20261202.md` identifies numerical conflicts
in LHLLD, multigrid and time integration that must be resolved on a future
upstream patch branch rather than inferred safe from this smoke test.
