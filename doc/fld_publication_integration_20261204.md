# WOR-114 / WOR-117 publication and upstream preparation

## Fixed references and scope

| Role | Commit or tree | Meaning |
| --- | --- | --- |
| RSG-free paper distribution source | `07a56f059cef8e60bbd9589ed574e3636e6fc353`; `src/` tree `746a47b858197419a21ad9662da3c6f3a92b5487` | Current code freeze, built from a reviewed snapshot with RSG-specific sources/data and research archives omitted. |
| Preserved integrated research source | `2719d60f079ef089e6800902f7d9a6a9b8112765`; `src/` tree `8d9c05b3d54dde8ac16527498eef76e2e74c67fc` | Original merge of paper candidate and reusable Schur solver; the RSG-inclusive research line is preserved at `ed103408b1a3c65e56093cdd99df261ad761d5e1`. |
| WOR-202 backup state | `2b199ca1a39b9b6d759a9036e04128ec98ffcb27`; `src/` tree `de3cc4ef39964a567a072b9cee185978a9734cfb` | First parent. The code delta from `53bf2ee17` is the four files in `9c3d04b84`. |
| Before backup and solver merge | `53bf2ee178cc50754decdc6cc4b51e928141f2c1` | Historical comparison source, not the selected public candidate. |
| Solver development history | `c2243804e3c392f3115c85a54da1b0f7e28c05d3` | Second parent; not a replacement publication source. |
| Princeton upstream main, read-only comparison | `1395e2f543f4368d448cb1a2cf92ba1f910e3416` | Remote `main` at audit time; verify again before any future submission. |
| Fork master | `053bc738d5c85dac717326b4338b34c7db4e715d` | Upstream-tracking branch, not the FLD paper source. |

The current distribution preparation is on
`codex/wor117-fld-paper-distribution-20261204` in its own worktree. The
RSG research branch, previous calculations and restarts are preserved.
The distributed source retains Newton's full-step backward retry
and `NRFLD`'s `SchurLinearSolverDriver` connection. The source difference
between the first parent and the merge includes the reusable linear solver,
native FGMRES/BiCGSTAB, shared solver/preconditioner interfaces, optional
Lis/PETSc adapters, geometry support and tests. `configure.py` changes too.
WOR-203 interpolation is outside the adopted publication change set.

Against the common ancestor `a5fcc9dc7d1d3d11857c8ae84b1ad7c9361d6c10`,
the original research merge changes 1,333 paths (161 under `src/`), while the pinned
Princeton main changes 147 (90 under `src/`). Twenty-three paths overlap
(20 under `src/`). A read-only `git merge-tree` reports the six text
conflicts listed below. These counts are an inventory of the entire research
branch, not the size of a proposed upstream PR.

## Adoption categories

| Category | Content | Publication handling |
| --- | --- | --- |
| Common core and proposed upstream functionality | Gray mixed-frame FLD, Newton–Schur, native FGMRES+MG, Schur driver/interfaces, guarded backward retry, conservative AMR/restart fixes, tested table hooks | Keep native libraries sufficient for the standard build. Preserve strict Newton, ordinary total-energy residual, positive finite energy and `failure_policy=abort` gates. |
| Paper reproduction assets | Selected collapse/solar inputs, historical source and binary receipts, external table acquisition instructions, analysis scripts, figure data | Pin separately from the current source; stage bulky or restricted assets outside an upstream code PR. |
| Optional or experimental, outside the FLD paper | Lis, PETSc, alternate Krylov/preconditioners, stellar SMR prototype, RSG development and unrelated interpolation trials | RSG calculations and assets are excluded from the FLD paper and its reproduction bundle. Do not describe stellar SMR as production-qualified or require external solvers for publication. |

The selected current 3D Schur default is native FGMRES+MG, as confirmed in
`src/linear_solver/schur_solver_config.cpp`. Low-dimensional configurations
select Jacobi by default. The earlier `53bf2ee17` source default was `mg`,
while saved paper inputs explicitly selected FGMRES+MG. Historical Method
and figure provenance must name the settings actually used.

## Verification status and remaining gate

`doc/nrfld_solver_integration_20261204.md` records a Lis/PETSc-free MPI
build, 9/9 two-rank dimension cases, 9/9 native default/explicit FGMRES+MG
cases, and a table-EOS/MHD/NR-FLD/HDF5/MPI collapse configuration build. The
merge itself has no saved-restart long collapse run. The WOR-202 XD
Convection and collapse short comparisons belong to the pre-solver-merge
source, with separate source/input/restart/binary receipts; they are prior
evidence, not a PASS on `2719d60f0`.

The earlier research merge's XD short saved-restart runs are jobs 355763
(collapse, 64 ranks, 30 cycles) and 355764 (solar, 56 ranks, 30 cycles).
Collapse passed the prespecified field and physical-history comparison gate
with strict convergence and zero retries. Solar strictly converged with the
same solver work counts and histories but exceeded the provisional `1e-8`
final-field match; a one-cycle paired diagnostic (355768) agreed to
roundoff. The author has accepted numerical health and physical validity,
rather than trajectory-level agreement with an older binary, as the criterion
for freezing the distribution code. This short solar continuation passes that
numerical-health screen; it does not qualify a new long-time solar result.
The failed exact-match diagnostic remains visible. See
`fld_reproducibility_manifest_20261204.md` for hashes and measured limits.

FLD-disabled local two-rank HD and MG-gravity histories matched the pinned
Princeton source byte-for-byte. The MHD/CT smoke run completed but its final
single-precision fields differed by up to `9.55e-6` relative to the upstream
field maximum. The full receipts and remaining non-regression scope are in
`wor117_nonfld_regression_20261204.md`; bytewise MHD equivalence is not
claimed.

These short replays record source commit and `src/` tree, input/restart/table/
binary SHA-256, compiler/MPI/HDF5 and build flags, ranks, environment
overrides, cycle range, Slurm IDs and end reason. They check finite fields,
strict Newton and recomputed Schur residual, retry count, AMR layout,
mass/energy history, and selected HDF5 fields against historical baselines.
The full long collapse trajectory was not rerun on the merge source. Any
later source-tree change or revised solar acceptance criterion needs a new
review of these gates. One FLD-disabled adaptive MHD/CT restart comparison
now passes within each source; see `wor117_nonfld_regression_20261204.md`.
OpenMP, other compilers, the standard MHD convergence suite and a broader
HDF5 matrix remain future upstream qualification work.

The earlier same-restart collapse comparisons found about 3–6% more FLD
time in the backup-capable source even with zero backup triggers and equal
solver work counts. Profiling localized the difference to FGMRES's local
Schur matrix action; its low-level cause remains unknown. This cost must
remain in review notes and be remeasured on the candidate binary before
making a performance claim.

## Reviewable upstream sequence

1. Generic AthenaArray and build/HDF5 compatibility fixes, each with
   FLD-disabled builds and tests.
2. EOS/opacity interfaces and explicit data-schema errors, without private
   table payloads.
3. FLD state and mixed-frame explicit transport, with a uniform diffusion
   and coupling gate.
4. Schur linear system, driver, native FGMRES+MG and guarded Newton retry,
   with 1D/2D/anisotropic-3D, residual and failure-policy gates.
5. Conservative AMR face and restart handling, with regrid, conservation,
   multi-rank restart and CT checks.
6. User guide, example inputs and small CI gates. Optional Lis/PETSc and
   application-specific pgens/assets can follow with separate review.

The six known text conflicts with the current upstream snapshot are
`configure.py`, `lhlld.cpp`, `multigrid_driver.cpp`, `athena_hdf5.cpp`,
`time_integrator.cpp` and `eos_table_class.cpp`; see
`fld_upstream_readiness_20261202.md` for the physical resolution and test
needed for each. The combined solver merge adds new shared interfaces, so
an upstream patch must be rebased and retested rather than mechanically
cherry-picked. No upstream repository or Wiki write is part of this work.

## Public version proposal for author review

The RSG-free code identity is frozen at source commit `07a56f059` and its
`src/` tree `746a47b858197419a21ad9662da3c6f3a92b5487`;
`fld_code_freeze_20261204.md` records that decision and its limits. After
license/redistribution checks and final review, prepare a versioned fork GitHub release and a
Zenodo software archive with a version DOI. Cite that DOI and the Athena++
method paper in the manuscript. Keep the exact figure-source provenance in a
separate manifest; a current release cannot be credited with generating
older figures. For each figure, package machine-readable data and a ReadMe
with file descriptions, units, reduction/source relationship and software
requirements. Put large data and restricted tables in appropriate separate
archives or publish acquisition/generation instructions. Record authorship,
licenses and checksums before deposit. The release, tag, DOI deposit and
upstream proposal require author/collaborator review and are not asserted
by this preparation branch.

This proposal follows the AAS Journals
[Software Policy](https://journals.aas.org/policy-statement-on-software/)
and [Data Guide](https://journals.aas.org/data-guide/). The code DOI should
identify the exact paper version; a changing branch URL alone does not do so.
