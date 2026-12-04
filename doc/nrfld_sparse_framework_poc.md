# WOR-196: isolated NR-FLD matrix-free solver PoC

## Scope and provenance

This experiment starts at Athena commit `a0464082941c2b21029fcdb742487a6696b06a7c`
on `exp/wor196-lis-poc-20261130`. It does not link into Athena++ or change its
default MG, FGMRES, or uniform PCG paths. The design follows the owned active
cells, seven-point Schur stencil, and explicit ghost exchange identified in
[WOR-195](https://linear.app/work-on-fld/issue/WOR-195). Lis API choices follow
[WOR-198](https://linear.app/work-on-fld/issue/WOR-198).

Lis is an optional dependency of this stand-alone test. The pinned upstream
source is [Lis 2.1.26](https://github.com/anishida/lis/tree/2.1.26), tag
`94e5f09331e0a1fa622f775b101566b14fb66543`. The repository's normal build
does not require Lis. No Athena++ production or paper source is changed.

## Interface and problem

`tst/nrfld_solver_poc/nrfld_solver_poc.cpp` defines `DistributedVector`,
`VectorOps`, `LinearOperator`, and `Preconditioner` with owned-cell semantics.
`SevenPoint` implements matrix-free diffusion plus optional positive-x upwind
drift. The callback registered by `lis_matrix_set_user` copies Lis's rank-local
vector into the native vector, calls `Apply`, and returns owned output. Its
MPI halo exchange is explicit. Lis's built-in identity and Jacobi are used;
the independent native identity/Jacobi classes document the minimal interface.

The exact solution is a sum of two sine products on a 12³ cell-centered grid.
The right-hand side is formed by applying the same operator to that solution.
Thus the solve checks algebraic consistency, not physical Schur coefficients.
The diffusion case is SPD; adding upwind drift makes the second case nonsymmetric.
`-scale none` and `-conv_cond nrm2_b` would use the same `||b||₂` scaling;
the present zero-initial-guess runs use Lis's default `||r₀||₂ = ||b||₂`.

## Reproduce

Build Lis with MPI outside this tree, for example:

```sh
curl -fsSL https://github.com/anishida/lis/archive/refs/tags/2.1.26.tar.gz -o /tmp/lis-2.1.26.tar.gz
tar -xzf /tmp/lis-2.1.26.tar.gz -C /tmp
cd /tmp/lis-2.1.26
./configure --enable-mpi --disable-shared --prefix=/tmp/wor196-lis-install CC=mpicc CXX=mpicxx
make -j8 && make install
```

Then, from `tst/nrfld_solver_poc`:

```sh
make CXX=mpicxx LIS_PREFIX=/tmp/wor196-lis-install
mpirun -np 1 ./nrfld_solver_poc 12 > results_serial.csv
mpirun -np 2 ./nrfld_solver_poc 12 > results_mpi2.csv
mpirun -np 1 ./nrfld_solver_poc 12 --edge > results_edge_serial.csv
mpirun -np 2 ./nrfld_solver_poc 12 --edge > results_edge_mpi2.csv
```

The CSV files in this directory contain every solver/preconditioner/problem
combination, with Lis status, iterations, Lis-reported and independently
recomputed relative residual, relative solution error, maximum rank solve
time, and maximum-rank process peak RSS. RSS is a process high-water mark,
so sequential rows are **not** incremental solver allocations. Millisecond
times are local smoke measurements and cannot establish a speed ranking.

| Problem / ranks | Method / preconditioner | Iterations | True relative residual | Result |
|---|---|---:|---:|---|
| SPD / 1 | GMRES / none, Jacobi | 2, 2 | 3.20e-14, 3.18e-14 | PASS, PASS |
| SPD / 1 | FGMRES / none, Jacobi | 2, 2 | 3.20e-14, 3.18e-14 | PASS, PASS |
| SPD / 1 | BiCGSTAB / none, Jacobi | 2, 2 | 2.20e-13, 2.20e-13 | PASS, PASS |
| drift / 1 | GMRES / none, Jacobi | 26, 26 | 6.17e-11, 6.09e-11 | PASS, PASS |
| drift / 1 | FGMRES / none, Jacobi | 26, 26 | 6.17e-11, 6.09e-11 | PASS, PASS |
| drift / 1 | BiCGSTAB / none, Jacobi | 20, 20 | 6.31e-11, 6.20e-11 | PASS, PASS |
| SPD / 2 | all six combinations | 2 each | 3.17e-14 to 2.21e-13 | 6 PASS |
| drift / 2 | GMRES, FGMRES / none, Jacobi | 26 each | 6.21e-11 to 6.25e-11 | 4 PASS |
| drift / 2 | BiCGSTAB / none, Jacobi | 20 each | 6.25e-11, 6.21e-11 | 2 PASS |

`lis_solve` return value alone is insufficient: the test also queries
`lis_solver_get_status` and checks the true residual and solution error. A
first attempt called `MPI_Finalize` after `lis_finalize`; Lis 2.1.26 also
finalizes MPI by default, so that failed. The adapter now calls
`lis_do_not_handle_mpi()` before `lis_initialize()` and leaves MPI lifecycle
with the caller. This is the same ownership choice used in the subsequent
[WOR-199 uniform MPI adapter](nrfld_lis_adoption_mpi_amr_gate.md).

The `--edge` mode exercises zero RHS, a nonzero initial guess, an exact
initial guess, and a forced one-iteration limit for GMRES, FGMRES, and
BiCGSTAB on the nonsymmetric stencil. BiCGSTAB also sees an inconsistent
zero operator with nonzero RHS, yielding `LIS_BREAKDOWN` (2) and true
relative residual 1. All 26 serial/MPI2 outcomes matched
expectations. The exact initial guess returned after one Lis iteration with
zero residual, confirming that the supplied initial vector was honored. On the forced
limit, **`lis_solve` returned zero while `lis_solver_get_status` returned
`LIS_MAXITER` (4)**; the independent relative residual remained around
0.66–0.71. The adapter must therefore check both status and true residual,
as WOR-199 does. Zero RHS returned exactly zero residual and error. The
nonzero-guess cases converged with true relative residual at most `2.1e-11`.
This toy test does not exercise other breakdown mechanisms, an actual
Athena++ MG V-cycle, Newton–Schur coefficients, or AMR/SMR. Real-system results are
documented separately.

## Next gate

WOR-199 has now passed serial and uniform MPI2 Schur gates. Variable MG
preconditioning remains with flexible methods. WOR-197's AMR/SMR and 3D
work follows separate coarse/fine, conservation, and restart gates.
