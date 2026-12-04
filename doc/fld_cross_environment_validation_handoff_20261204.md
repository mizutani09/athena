# FLD cross-environment validation handoff (2026-12-04)

## Checkout identity

Fetch `mizutani09/athena` branch
`codex/wor117-fld-paper-distribution-20261204` for every new validation. Its
frozen code snapshot is commit `07a56f059cef8e60bbd9589ed574e3636e6fc353`
and `src/` tree `746a47b858197419a21ad9662da3c6f3a92b5487`. Subsequent
commits on this branch only update documentation and receipts; record the
exact checked-out **full commit** and verify `git rev-parse HEAD:src` equals
that tree before running. No official release tag exists yet. Do not use the
fork's `master` or the local RSG research branch as the FLD paper source.

The earlier integrated source `2719d60f079ef089e6800902f7d9a6a9b8112765`
was used for development comparison; it is not the publication checkout and
is not currently advertised as a fetchable fork branch. The historical
pre-merge paper candidate is available on
`codex/wor114-paper-integration-clean-20261130` at
`53bf2ee178cc50754decdc6cc4b51e928141f2c1`, for read-only comparison.
WOR-203 interpolation and RSG/SMR application work are outside this code
freeze.

## XD exact-source short replay

| Case | Slurm job | Start to end | Source binary SHA-256 | Result |
| --- | --- | --- | --- | --- |
| Rotating collapse | `355816`, 64 ranks, M-test-a | cycle 2400 to 2430 | `f00a8ba38cb0057176b25223e3326eb8e2cdf4ad55dd5c94ef1fefe10b924202` | Exit `0:0`; 30/30 Newton converged; 90 Newton updates, 897 FGMRES iterations, 0 backward retries. Versus integrated-source job `355763`, major physical history relative difference at most `6.065e-14`; `divB_max` absolute difference `3.808e-11` near zero. |
| Solar local box | `355817`, 56 ranks, M-test-a | cycle 13842 to 13872 | `ec7ebb214e9a16e25cdddfb9570d8ba699d053166c1b36d0a6d5f8f30bfc8cca` | Exit `0:0`; 30/30 Newton converged; 120 Newton updates, 2929 FGMRES iterations, 0 backward retries. History data match integrated-source job `355764` exactly, including mass and energy columns. |

Both outputs ended on their cycle limit and had empty stderr. The histories
are finite. The final HDF physical arrays have **not** been compared for
these exact-source jobs. The comparison JSON and source/input/restart/table/
binary/output SHA-256 receipts are in
`wor117_xd_replay_20261204/{collapse_355816,solar_355817}/`. The raw HDF and
logs remain in independent XD directories under
`/work/mizutaniks/wor117/paper_clean_20261204/runs/`; the checked-in
receipts do not include large output files. These short runs do not replace
new figure calculations or demonstrate a full long-collapse trajectory.

## Independent validation matrix

| Workstream | Input / test entry | Minimum result to report |
| --- | --- | --- |
| Clean native solver build and dimensions | `doc/fld_user_guide_draft.md`; `tst/nrfld_solver_poc/wor200_dimension_gate.py` | No Lis/PETSc requirement; MPI build and 2-rank 1D, 2D, anisotropic 3D results. Existing local reference: 9/9 dimension and 9/9 native-default equality cases. |
| Core FLD verification | Inputs under `inputs/radiation/`; figure inventory in `doc/fld_reproducibility_manifest_20261204.md` | Coupling, diffusion, conservation, shock, streaming, AMR interface/regrid/restart as relevant; report tolerances and failed cases individually. |
| Saved-restart application health | The selected collapse and solar inputs/restart/table hashes in the receipts above; `tst/nrfld_validation/run_wor117_candidate_restart_xd.sbatch` is a site-specific template | Strict Newton and linear true-residual results, finite positive energies, backup trigger count, cycle completion, physical histories and final HDF fields. Solar need not reproduce a chaotic older trajectory bit-for-bit; report physical/numerical health explicitly. |
| FLD-disabled non-regression | `tst/nrfld_validation/run_wor117_nonfld_smoke.sh`, `run_wor117_nonfld_amr_restart.sh`; `doc/wor117_nonfld_regression_20261204.md` | HD, MHD/CT, MG gravity, MPI AMR/restart. Existing short MHD result differs from upstream by up to `9.55e-6` relative to field maximum; preserve that result, and run standard convergence tests before claiming upstream equivalence. |
| Upstream patch qualification | `doc/fld_publication_integration_20261204.md`; `doc/fld_upstream_readiness_20261202.md` | Start from the actual upstream-targeted patches, then rerun build/FLD and non-FLD gates after conflict resolution. Existing source-branch tests are not automatically tests of a rebased patch set. |

For every new run, record the full source commit and `src/` tree, build/configure
command, binary SHA-256, effective input and overrides, restart/import/table
SHA-256, MPI ranks and runtime environment, job ID, output hashes, solver
settings, termination reason, and analysis-script SHA-256. Keep raw results
and large or restricted tables outside the public code repository until
their distribution terms are resolved. Paper figures predating this source
retain their historical execution identity until recomputed.

## Upstream integration assessment

The functionality fits Athena++'s mesh, task, reconstruction, EOS and
multigrid architecture, and the native FGMRES+MG standard path has no
external solver dependency. It is **not** a clean one-step merge. The RSG-free
distribution differs from the upstream common ancestor in 157 `src/` files
and about 35,000 added lines. The current Princeton `main` at
`1395e2f543f4368d448cb1a2cf92ba1f910e3416` remains the audited tip;
a dry `git merge-tree` against this branch reports six text conflicts in
`configure.py`, `lhlld.cpp`, `multigrid_driver.cpp`, `athena_hdf5.cpp`,
`time_integrator.cpp`, and `eos_table_class.cpp`. These touch behavior, not
just formatting. Additional auto-merged common paths also require review.

Use the staged patch sequence in `doc/fld_publication_integration_20261204.md`:
generic safety/build changes; table hooks; FLD transport; Schur driver and
native solver with guarded retry; conservative AMR/restart; then tests and
documentation. Keep paper application pgens, bulky receipts and external
tables separate from the minimal upstream series. Non-FLD MHD/CT evolution
already has a small measured difference, so the upstream-targeted code needs
quantitative standard MHD tests. No Princeton PR or Wiki update is authorized
by this handoff.
