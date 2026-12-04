# NR-FLD linear solver integration (2026-12-04)

This integration combines the paper candidate at `2b199ca1a` with the
isolated solver work at `c2243804e`. It is staged in the independent branch
`codex/wor114-solver-integration-20261204`; the publication worktree and its
source are untouched.

The solver side adds `SchurLinearSolverDriver`, independent linear solver and
preconditioner interfaces, native FGMRES and BiCGSTAB, optional Lis and PETSc
adapters, dimensional geometry support, and the associated validation cases.
The implicit default remains native FGMRES with MG. The experimental stellar
SMR prototype remains guarded and is outside the current production scope.

The merge had three source conflicts. `Newton_Raphson.hpp` and
`Newton_Raphson_driver.cpp` retain the paper candidate's full-solve and
backward-error retry state while adopting the generic correction-smoothing
name. `NRFLD.cpp` constructs `SchurLinearSolverDriver` and retains the paper
candidate's backward-retry configuration and diagnostic output.

## Local verification

- `python3 configure.py --prob=nrfld_diff_amr_interface -nrmgfld -mpi
  --ccmd=mpicxx && make -j8`: pass, without Lis or PETSc.
- `wor200_dimension_gate.py --no-lis`: 9/9 pass with two MPI ranks across 1D,
  2D, and anisotropic 3D. The greatest true relative residual was
  `2.20e-14` in 1D, `2.92e-15` in 2D, and `1.09e-15` in 3D.
- `wor201_native_default_gate.py`: 9/9 pass. The implicit default and
  explicit FGMRES+MG produced the same history; each took four Krylov
  iterations per cycle, with maximum relative residual `1.72e-11`.
- The publication collapse configuration (`protostellar_core_fld`, table EOS,
  MHD, MG gravity, NR-FLD, HDF5, MPI) also built successfully without Lis or
  PETSc. This integration did not rerun the long collapse simulation.

Local outputs are under `/tmp/wor114-solver-integration-dimension-20261204`
and `/tmp/wor114-solver-integration-default-20261204`. No cluster job was
submitted for this integration.
