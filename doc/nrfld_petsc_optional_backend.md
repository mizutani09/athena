# Optional PETSc backend for NR-FLD Schur solves

The default remains the built-in FGMRES+MG solver in 3D and FGMRES+Jacobi in
1D/2D. PETSc is loaded only by a build configured with `--petsc`; Lis remains
independently optional.

## Build

Install a double-precision PETSc built with the same MPI implementation as
Athena++. Its `PETSc.pc` must be visible to `pkg-config`:

```sh
pkg-config --modversion PETSc
python3 configure.py --prob=nrfld_diff_amr_interface -nrmgfld -mpi -hdf5 -h5double --petsc
make -j8
```

If PETSc is installed in a private prefix, set `PKG_CONFIG_PATH` to its
`lib/pkgconfig` directory. Static PETSc packages may also need their
BLAS/LAPACK libraries passed through `--lib` or the platform linker flags.
The `--petsc` flag is valid only with MPI, NR-FLD, and double precision.
Without `--petsc`, no PETSc header or library is required. Selecting PETSc
in that build exits with a configuration error.

## Input

```ini
<nrfld>
linear_solver = petsc
petsc_method = fgmres
linear_preconditioner = mg_vcycle
```

Supported methods are `fgmres`, `gmres`, and `bcgs` (PETSc's BiCGSTAB).
Supported preconditioners are `none`, `jacobi`, and `mg_vcycle`.
FGMRES accepts all three. GMRES and BCGS accept only the fixed linear
none/Jacobi choices; the MG V-cycle may be variable and is rejected for
those methods.

The adapter uses PETSc `MATSHELL` for the existing matrix-free Schur action
and `PCSHELL` for Jacobi/MG. It copies owned cells to and from PETSc MPI
vectors; Athena++ retains boundary exchange and MG. Every solve is checked
against the true relative residual target before its correction is stored.
PETSc's assembled-matrix preconditioners are not exposed by this shell
adapter.

## Local regression

```sh
python3 tst/nrfld_solver_poc/wor199_petsc_gate.py --binary bin/athena --out /tmp/petsc-known
python3 tst/nrfld_solver_poc/wor199_petsc_coupled_gate.py --binary bin/athena --out /tmp/petsc-coupled
```

PETSc 3.26.2 passed 13/13 known-solution cases and 9/9 coupled drift
cases on two MPI ranks. FGMRES+MG also passed short static/adaptive 3D
AMR cases on four ranks, matching the native final field. The adaptive
run did not actually regrid. Long collapse and large-scale PETSc
performance remain to be measured. Results and XD comparison are in
[the HTML report](nrfld_petsc_optional_and_xd_20261203.html).
