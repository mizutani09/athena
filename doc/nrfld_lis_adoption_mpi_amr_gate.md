# WOR-199: optional Lis adoption and uniform MPI gate

The figures and result tables for discussion are collected in the
[standalone HTML summary](nrfld_lis_experiment_summary.html).
The follow-up [extended solver survey](nrfld_lis_extended_solver_survey.md)
records additional Lis methods, problem-dependent failures, three one-rank
fault gates, and repeated small timing/memory observations.

## Decision and scope

Adopt Lis 2.1.26 as an **optional experimental backend for the NR-FLD
Newton–Schur linear solve**. The native MG, FGMRES+MG, and uniform PCG choices
and their stopping rules remain the default. Keep the Schur operator,
distributed owned-cell packing, correction ghost exchange, true-residual
check, and MG V-cycle in Athena++; Lis supplies Krylov iteration. This gives
one narrow adapter instead of a general Athena++ solver library or CSR copy.
The WOR-196 `LinearOperator` / `VectorOps` / `Preconditioner` PoC remains a
separate small design probe; the production path does not add another general
interface layer until a second use case requires it.

This worktree branches from `25c8671775c035f7ccad3a9323149a1808c9c7d7`
(WOR-199 serial experiment), ultimately from paper candidate `a04640829`.
It does not alter any WOR-114 branch or worktree. WOR-195 audited the current
Schur operator and vector ownership; WOR-198 reviewed Lis's USER implementation.

The [Lis 2.1.26 User Guide](https://www.ssisc.org/lis/lis-ug-en.pdf) describes
USER shell matrices, local/global sizes, and MPI communicators. The
[tagged Lis source](https://github.com/anishida/lis/tree/2.1.26) implements
`lis_do_not_handle_mpi()`, which is called before `lis_initialize()` to leave
MPI initialization/finalization with Athena++. Its installed configuration
must be visible in C++ (`LIS_USE_INSTALLED_CONFIG`); otherwise `LIS_Comm` can
have the wrong ABI and crash in `MPI_Comm_size`. The tested OpenMPI C++ build
also needs `-DOMPI_SKIP_MPICXX` for the Lis header's C linkage. The adapter
checks the linked/header Lis ABI at runtime. We do not vendor Lis.

[PETSc's matrix-free shell interface](https://petsc.org/main/manual/mat/)
supports keeping an application's operator and ownership under its control.
[PETSc's FGMRES documentation](https://petsc.org/release/manualpages/KSP/KSPFGMRES/)
supports using a flexible Krylov method for a changing or nonlinear
preconditioner. Accordingly, the MG V-cycle is offered only with Lis FGMRES;
identity/Jacobi can be tested with the other Lis methods. The existing
[Athena++ AMR multigrid study](https://arxiv.org/abs/2302.13903) motivates
keeping coarse/fine correction boundaries and task scheduling in Athena++.

## Implementation boundary

The MPI path is enabled only by `NRFLD_LIS_MPI` and `-mpi`. It packs all local
uniform MeshBlocks in existing `vmg_` order, lets Lis determine global vector
length from rank-local lengths, and calls the existing correction boundary
task for every matrix-free multiply. The independent residual is
`||b-Ax||_2/||b||_2` with a global MPI reduction; a zero RHS uses absolute
residual. Reported solve time and process high-water RSS are rank maxima.
Any rank's setup/solve/residual failure prevents returning a correction.
Zero-local-block ranks and AMR/SMR are rejected. A changing repartition during
a solve, alternate communicators, failures during active MPI communication,
and AMR coarse/fine ghost behavior have not been validated. Fatal exceptions
or invalid state in Lis USER matvec/MG callbacks trigger `MPI_Abort` in the
opt-in MPI build; two rank-1 injections after boundary exchange and V-cycle
completed without timeout. See the extended survey for the exact gate and
its limits.

## Small local verification

The final opt-in MPI build used these flags (the installation prefix is a
local example, not a vendored dependency):

```sh
python3 configure.py --prob=nrfld_diff -nrmgfld -hdf5 -mpi --ccmd=mpicxx \
  --include=/tmp/wor196-lis-install/include \
  --lib_path=/tmp/wor196-lis-install/lib --lib=lis \
  '--cflag=-DNRFLD_LIS_MPI -DOMPI_SKIP_MPICXX'
make clean && make -j8
mpirun -np 2 bin/athena -i tst/nrfld_solver_poc/athinput.wor199_uniform_diff \
  -d /tmp/wor199-mpi-repro time/nlim=1 \
  mesh/nx1=16 mesh/nx2=16 mesh/nx3=16 \
  meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8 \
  nrfld/linear_solver=lis_user nrfld/lis_method=fgmres \
  nrfld/lis_preconditioner=mg_vcycle
```

Source commit: `7f4b0eba8568b37b02ab0663f0fe96b64c9be7b1` before this
documentation update. The final opt-in MPI executable built from that source
had SHA256 `1adffa8a2aac28f9945e9938b5ada860b69217134c57f28a1e39308fd4d33ea4`.
The recorded smoke run after this clean build again yielded 5 and 4 inner
iterations with maximum true residual `1.4016752652076179e-10`.

Results and per-case settings are in
[`wor199_mpi_uniform_results.csv`](../tst/nrfld_solver_poc/wor199_mpi_uniform_results.csv).
All runs used two local MPI ranks, Lis 2.1.26, 8-cubed MeshBlocks, and
independently checked Schur residuals. The diffusion runs used 2 or 8 total
MeshBlocks; the coupled closed-box run used 2 blocks and two time steps.
Native FGMRES+MG and Lis FGMRES+MG used the same linear iteration counts:
`4,3` (2-block diffusion), `5,4` (8-block diffusion), and
`4,5,5,5,4,4,4` (coupled). All Lis runs converged, including BiCGSTAB with
no preconditioner. All three float32 diffusion slice series matched native
bitwise. The coupled full-domain float64 fields differed by at most
`3.9e-15` after field scaling. The largest independent Lis true relative
Schur residual was `8.90e-9` in the coupled case; 8-block BiCGSTAB reached
`7.66e-9`. The native comparison's largest was also `8.90e-9` in the
coupled case. Timing is one short sample per
case; it does not establish a speed or memory advantage. Native peak RSS was
not captured, so memory is only reported for Lis runs.

After the final local-size overflow guard was added, `make -j8` completed and
a 2-rank/8-block one-step FGMRES+MG smoke run again converged with 5 and 4
inner iterations and maximum true residual `1.4016752652076179e-10`.
The same worktree was then configured **without Lis** (`--prob=nrfld_diff
-nrmgfld -hdf5 -mpi --ccmd=mpicxx`); `make clean && make -j8` passed and
the 2-rank/8-block one-step default MG solve converged. The current local
build configuration therefore has no Lis linkage; the opt-in Lis build and
its results are recorded above.

A first MPI attempt crashed in `MPI_Comm_size` because the client used the
serial Lis header layout; the installed-config define and ABI check resolved
that mismatch. A trial with 16×16×8 MeshBlocks failed the *native* NR-FLD
baseline's cubic-block requirement; all comparisons use 8×8×8 blocks. These
are build/problem constraints rather than evidence of Krylov failure.

The follow-up [uniform MPI coupled restart gate](nrfld_lis_mpi_restart_gate.md)
compares two continuous steps with one step plus checkpoint/restart for
native and Lis FGMRES+MG. Both passed the exact-time, Newton, field,
mass, and energy checks. This is a short uniform-grid gate; AMR restart
remains untested for Lis.

## AMR gate and next experiments

The native FGMRES static AMR Test C gate is in
[`athinput.wor199_amr_linearity_gate`](../tst/nrfld_solver_poc/athinput.wor199_amr_linearity_gate).
Its 2-rank one-step run converged; the existing diagnostic found relative
additivity `2.88e-16` and homogeneity `6.10e-16`. This checks the baseline
operator for this case only; **Lis AMR is not implemented or validated**.
Before enabling it, verify level-aware packing, coarse/fine correction ghost
exchange, same-operator true residual, ranks with no local cells, and
conservative updates across static and changing refinement. Then repeat
Newton convergence and full-field comparisons on saved uniform and AMR cases.
Keep WOR-197's broader AMR/SMR and production 3D work behind those gates and
the WOR-114 paper freeze. Do not infer performance from the current tiny runs;
repeat controlled timing and peak-memory measurements if solver selection is
needed for production.
