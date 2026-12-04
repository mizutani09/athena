# WOR-199/197: 2026-12-02 final local regression gate

Source commit: `5e6f774958f5a9f2a8674b1a215505663c4a159a` on the isolated
`exp/wor199-lis-mpi-20261130` branch. Binaries were built from a `git archive`
snapshot in `/tmp/wor199-final-gates-20261202`, leaving the worktree and
WOR-114 publication source untouched. Lis is 2.1.26. Native and Lis paths in
each row pair use **the same binary**, MPI ranks, input physics and convergence
target. Lis selects `fgmres` with the registered MG V-cycle. The input and
binary hashes, individual status, iteration, residual, wall and launcher RSS
are in `tst/nrfld_solver_poc/wor199_final_regression_20261202.csv`; the JSON
also records restart checkpoints and no-Lis provenance. The runner is
`run_wor199_final_regression.py`.

| Case | MPI ranks | Cycles | Native/Lis status | Native/Lis linear iterations | Max true relative residual | Lis field difference vs native | Native/Lis wall (s) |
|---|---:|---:|---|---:|---:|---:|---:|
| couple | 2 | 20 | PASS/PASS | 0/20 | 0 | 0 | 0.62/0.52 |
| diffusion | 2 | 20 | PASS/PASS | 178/178 | 6.91e-9 | 1.40e-16 | 1.24/1.40 |
| Marshak | 2 | 34 | PASS/PASS | 1433/1433 | 9.24e-9 | 0 | 5.35/5.04 |
| shock tube | 2 | 1331 | PASS/PASS | 4027/4027 | 2.25e-12 | 3.20e-15 | 47.37/46.65 |
| static 3D cuboid refinement | 4 | 4 | PASS/PASS | 33/33 | 9.16e-9 | 2.01e-16 | 2.34/2.07 |
| adaptive 3D cuboid AMR | 4 | 6 | PASS/PASS | 37/37 | 9.13e-9 | 2.02e-16 | 2.39/2.42 |

The couple case has a zero Schur RHS, so its iteration counts have no solver
performance meaning. Each wall measurement is a single short run and does not
establish a speed ranking. GNU `time` RSS on `mpirun` is the launcher maximum,
not total MPI rank memory.

## AMR/SMR and restart

The 3D static cuboid is a **static mesh refinement smoke test**, not a full
solar-convection SMR application. The adaptive case performs a programmed
regrid at cycle 2. At four ranks, both native and Lis passed split restart:
static 2+2 cycles differed from continuous execution by 5.86e-14; adaptive
3+3 cycles differed by 2.27e-14. Time and final leaf topology matched in all
four comparisons. Adaptive two-rank and four-rank final fields also matched:
native difference 0, Lis difference 2.02e-16. The restart runner is
`run_wor197_final_restart.py`.

These short tests support the opted-in Lis USER+MG path on the tested AMR
topology. They do not establish production 3D convergence, arbitrary regrid
patterns, zero-local-block ranks, or large-rank scaling. No XD job was needed
for this local gate; the earlier two-node XD trial remains in
`doc/nrfld_lis_verification_amr_gate.md`.

## Optional dependency and source boundary

The same source commit compiled without Lis and completed the 20-cycle
diffusion case on two MPI ranks. Its final HDF5 field matched the Lis-enabled
binary's native FGMRES field exactly (scaled difference 0). The no-Lis binary
SHA-256 is recorded in the JSON. The publication worktree
`athena-wor114-paper-integration-clean-20261130` remains clean at
`6496242d9441180ebc5c08795bccb75394ced8e3`.

## Interpretation

These gates strengthen the case for retaining Lis as an optional NR-FLD
backend. Existing native FGMRES+MG remains the implicit default. A default
switch needs repeated, matched end-to-end measurements on representative
table-EOS AMR collapse and HD/MHD production inputs. Standard BiCGSTAB+MG
with direct coarse solves remains a documented true-residual breakdown case;
the legacy-coarse configuration passed 2 steps but **failed when extended to a
4-step table-EOS AMR trial**. It completed two Newton steps, then stopped in
cycle 2 at Lis status 2 (`LIS_BREAKDOWN`) after 146 iterations in the failing
solve. Its independently computed true relative residual was 3.30455e-5,
above the 1e-6 target. The failure occurred after 91.5 s. The exact input,
log and binary hashes are archived in
`tst/nrfld_solver_poc/wor199_table4_extension_20261202.json`. In the matching
4-step table-EOS input, Lis FGMRES+MG with direct coarse solve completed all
four cycles in 50.9 s, with maximum true relative residual 9.93e-7. The
coarse solver differs by design, so the time numbers compare viable
configurations rather than isolate the Krylov method. BiCGSTAB+MG is not the
preferred default. See
`doc/nrfld_lis_default_and_bicgstab_mg_20261201.html` for the detailed
solver/preconditioner comparison and failure mechanism.
