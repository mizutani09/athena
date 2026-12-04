# WOR-199: first uniform NR-FLD Schur connection

This is the first serial experiment. The later
[extended solver survey](nrfld_lis_extended_solver_survey.md) adds eight
opt-in Lis methods and compares them on toy and real uniform MPI systems;
its failures and scope supersede the original three-method inventory here.

## Boundary

This stacked experimental branch starts from WOR-196 commit
`2c0f9c733d12e8d9e0bc47b4ef0f92fe2db39051`, whose parent is publication
candidate `a0464082941c2b21029fcdb742487a6696b06a7c`. The paper worktree
and its source were not edited. The implementation follows the existing
Schur/vector/MG audit in [WOR-195](https://linear.app/work-on-fld/issue/WOR-195)
and the Lis USER source review in
[WOR-198](https://linear.app/work-on-fld/issue/WOR-198).

`nrfld/linear_solver=lis_user` is available only if the experimental build
defines `NRFLD_LIS_SERIAL` and links serial Lis 2.1.26. The default `mg`,
existing `fgmres`, and `uniform_pcg` selection and stopping code are unchanged.
The adapter rejects multiple MeshBlocks and AMR/SMR. It uses the current
`NRFLD::coeff_`/`src_`, the same 14 coefficient slots and correction boundary
task as the native FGMRES fine operator, and rechecks the true Schur residual
before returning the correction to Newton. Lis's serial lifecycle is contained
inside each solve. This branch tested serial Lis only. The subsequent
[WOR-199 MPI gate](nrfld_lis_adoption_mpi_amr_gate.md) uses Lis 2.1.26
`lis_do_not_handle_mpi()`, so Athena++ retains ownership of MPI lifecycle.

## Reproduce

Build serial Lis 2.1.26 under `/tmp/wor199-lis-serial-install`, then configure
this worktree. The local HDF5 headers came from an OpenMPI package, so
`mpicxx` was used as a compiler wrapper even though `-mpi` is **off**:

```sh
python3 configure.py --prob=nrfld_diff -nrmgfld -hdf5 --ccmd=mpicxx \
  --include=/tmp/wor199-lis-serial-install/include \
  --lib_path=/tmp/wor199-lis-serial-install/lib --lib=lis \
  --cflag=-DNRFLD_LIS_SERIAL
make clean && make -j8
bin/athena -i tst/nrfld_solver_poc/athinput.wor199_uniform_diff \
  -d /tmp/wor199-gmres nrfld/linear_solver=lis_user nrfld/lis_method=gmres
```

The input is a one timestep, 16³, one MeshBlock diffusion test. It uses
`only_rad=true`; this is a real NR-FLD Schur solve, but does not exercise
gas/radiation coupling or mixed-frame drift. To repeat all methods, set
`nrfld/linear_solver` to `mg`, `fgmres`, or `lis_user`, with the latter's
`lis_method` in `{gmres,fgmres,bicgstab}` and `lis_preconditioner` in
`{none,jacobi}`. The independent Lis PoC remains in WOR-196.

## One timestep local measurements

All runs used the same executable and input except solver selection, one rank,
one thread, `fgmres_threshold=1e-8`. The [CSV](../tst/nrfld_solver_poc/wor199_uniform_diff_results.csv)
holds individual values. The inner iterations shown are per Newton solve;
the Lis maximum true residual is independently recomputed by the Athena
adapter after `lis_solve`. Native FGMRES recomputes its true residual at
restart boundaries. MG's linear true residual is not emitted by this run.

| Method / preconditioner | Newton iterations | Inner iterations | Max true Schur relative residual | Final Newton L2 | CPU s | Peak RSS MiB | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| MG | 12 | — | — | 1.25e-11 | 0.186 | 31.70 | PASS |
| native FGMRES / MG | 2 | 5, 4 | 1.40e-10 | 1.74e-14 | 0.0857 | 32.89 | PASS |
| Lis GMRES / none | 2 | 8, 8 | 1.72e-14 | 5.53e-17 | 0.0568 | 32.83 | PASS |
| Lis FGMRES / none | 2 | 8, 8 | 1.72e-14 | 5.53e-17 | 0.0703 | 33.46 | PASS |
| Lis BiCGSTAB / none | 2 | 6, 6 | 7.66e-9 | 1.93e-12 | 0.0637 | 32.85 | PASS |
| Lis GMRES / Jacobi | 2 | 8, 8 | 3.51e-14 | 7.10e-17 | 0.0683 | 32.76 | PASS |
| Lis FGMRES / MG V-cycle | 2 | 5, 4 | 1.40e-10 | 1.74e-14 | 0.0687 | 33.37 | PASS |

One cycle and one timing sample are too short for a speed ranking. The Lis
methods without the user MG option use no MG. The displayed inner stopping
criteria are not identical to the native FGMRES+MG path's effective
convergence trajectory. These values
show that the actual Schur callback and Newton handoff run; they do not prove
an end-to-end advantage. The final x-slice HDF5 arrays matched bitwise across
these runs at the configured **single-precision output**, which is not a
full-precision or whole-domain equivalence test.

## Failure observed and next gates

The first Lis GMRES run failed with `ILL_ARG` because Lis 2.1.26 reports
`Option conv_cond is not implemented for solver GMRES` for `-conv_cond nrm2_b`.
The adapter now fixes a zero initial guess and uses Lis's default residual
criterion, while independently checking `||b-Ax||₂/||b||₂` before accepting.
Zero RHS uses an absolute residual check. Any Lis failure, nonfinite residual,
or true residual above the requested tolerance aborts this opt-in solve.

A second build with **no** Lis flag or library compiled and ran default MG.
Its final Newton status line was identical to the Lis-enabled build's MG run.
The no-Lis build and default MG run passed again after adding the experimental
MG callback; the final Newton L2 remained 1.2504091777833651e−11.
Lis FGMRES with the experimental MG user preconditioner also converged in
this 16³ case: the two solves needed 5 and 4 iterations, matching native
FGMRES+MG. Its final single-precision HDF5 slice matched the native result
bitwise.
The coupled uniform follow-up is recorded in
[WOR-199 coupled closed-box experiment](nrfld_lis_coupled_closed_box_experiment.md).
MPI lifecycle, multiple MeshBlocks, regridding, and AMR/SMR remain outside
this branch and belong to later gates including WOR-197.
