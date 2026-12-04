# WOR-199: optional Lis adoption and uniform MPI gate

The figures and result tables for discussion are collected in the
[standalone HTML summary](nrfld_lis_experiment_summary.html).
The follow-up [extended solver survey](nrfld_lis_extended_solver_survey.md)
records additional Lis methods and problem-dependent failures. The
[preconditioner and scale study](nrfld_lis_preconditioner_scale_study.md)
compares the larger real Schur problem and separate USER/CSR toy probes. The
[verification and AMR gate](nrfld_lis_verification_amr_gate.md)
records four verification problems, static-AMR C1/C3, one adaptive coarsening
path, eight MPI failure
outcomes, and repeated shock-tube timing/memory observations.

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
preconditioner. Accordingly, Lis FGMRES+MG remains the recommended flexible
combination. An explicit `lis_allow_fixed_mg_bicgstab=true` experiment also
permits BiCGSTAB+MG when FAS and residual-minimizing prolongation are disabled
and multilevel correction prolongation is constant with
`nrfld/coarse_solver=legacy`. Its fixed-cycle
assumption does not guarantee convergence: the table-EOS AMR collapse test
reported breakdown at a true-residual target of 1e-6. An isolated Lis 2.1.26
instrumentation run showed a BiCGSTAB recursive residual of 7.95e-7 but a
certified and independently computed residual of 2.06e-6 at iteration 85;
Lis changed the apparent success to `LIS_BREAKDOWN`. The Schur operator's
additivity probe was 9.50e-17, while the MG callback's was 2.24e-9; repeating
the same MG input was bitwise identical. Tightening the tolerance and bounded
restarts did not complete this direct-coarse AMR case. Switching only the
coarse solver to `legacy` reduced the MG additivity error to 5.36e-16 and
allowed BiCGSTAB+MG to complete the same two-step AMR case at 1e-6 in two
ordinary Lis builds, including the new startup guard. It took 59.2–64.5 s
versus 43.3 s for FGMRES+MG with direct
coarse solve; FGMRES+MG with legacy coarse solve hit its 300-iteration cap.
The adapter now records an independent
true residual on numerical nonconvergence when the returned iterate is finite.
The [diagnostic HTML report](nrfld_lis_default_and_bicgstab_mg_20261201.html)
separates these measurements from the production library. Identity/Jacobi can be tested
with the other Lis methods. The existing
[Athena++ AMR multigrid study](https://arxiv.org/abs/2302.13903) motivates
keeping coarse/fine correction boundaries and task scheduling in Athena++.

An opt-in `lis_allow_fixed_mg_gmres=true` path applies the same fixed-cycle
conditions to Lis GMRES+MG. It is intended for a stationary correction
preconditioner; FGMRES+MG remains the general choice when the MG action may
vary. GMRES+MG completed the 2-rank uniform Test C (4 cycles) and the first
cycle of a 112-rank periodic 3D HD pilot. A same-binary, same-node 10-cycle
comparison gave 3.155 s/step and 148 linear iterations for FGMRES+MG versus
4.656 s/step and 342 iterations for GMRES+MG (three repeats, nine measured
steps each). This supports keeping FGMRES+MG as the default Lis combination.
The GMRES flag defaults to false.

## Implementation boundary

The MPI path is enabled only by `NRFLD_LIS_MPI` and `-mpi`. It packs all local
owned MeshBlocks in existing `vmg_` order, lets Lis determine global vector
length from rank-local lengths, and calls the existing correction boundary
task for every matrix-free multiply. The independent residual is
`||b-Ax||_2/||b||_2` with a global MPI reduction; a zero RHS uses absolute
residual. Reported solve time and process high-water RSS are rank maxima.
Any rank's setup/solve/residual failure prevents returning a correction.
Zero-local-block ranks are rejected. Static multilevel is allowed only with
`nrfld/lis_allow_static_amr=true`; adaptive regridding additionally requires
`nrfld/lis_allow_adaptive_amr=true`. Both flags default off. One small
adaptive coarsening path passed. A four-rank restart also passed a controlled
refinement/coarsening path, but other refinement criteria are unvalidated.
A changing repartition during a solve, alternate communicators, failures
during active MPI communication, and broader AMR coarse/fine ghost patterns
have not been validated. Fatal exceptions, invalid state, and nonfinite
values in Lis USER matvec/MG callbacks trigger `MPI_Abort` in the
opt-in MPI build; rank-1 injections before/after boundary exchange, after
V-cycle, and in a matvec output completed without timeout. See the extended
survey for the exact gate and its limits.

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
mass, and energy checks. This is a short uniform-grid gate; the later
static-AMR split restart gate is reported below.

## AMR gate and next experiments

The native FGMRES static AMR Test C gate is in
[`athinput.wor199_amr_linearity_gate`](../tst/nrfld_solver_poc/athinput.wor199_amr_linearity_gate).
Its 2-rank one-step run converged; the existing diagnostic found relative
additivity `2.88e-16` and homogeneity `6.10e-16`. The subsequent optional
Lis static-AMR gate passed C1/C3 one-step and C3 ten-step comparisons on
18 level-0/1 leaf blocks. Lis FGMRES+MG had the same six inner iterations
and `3.27e-9` independently recomputed global Schur relative residual in
the one-step C3 run; its field differed from native by `2.03e-16`. The
ten-step FGMRES+MG field and the five-step restart continuation matched
native and direct paths bitwise. Full rows and limits are in the
[verification and AMR gate](nrfld_lis_verification_amr_gate.md).
Under both experimental flags, a six-step adaptive Test C run regridded from
18 level-0/1 blocks to four level-0 blocks. Lis FGMRES+MG, BiCGSTAB, and
Orthomin all completed; the FGMRES+MG field matched native bitwise, and its
cycle-2 checkpoint/restart matched its direct path bitwise. The full 4/4
comparison is in
[`wor197_dynamic_amr_gate.csv`](../tst/nrfld_solver_poc/wor197_dynamic_amr_gate.csv).
The four-rank follow-up reproduced the two-rank final field bitwise and
passed a 4→18→4-block restart refinement/coarsening path. Eight ranks could
not continue after coarsening to four blocks because Athena++ itself rejected
the layout in `CalculateLoadBalance`; this did not exercise the Lis guard.
On XD2000, eight ranks on one node passed a small 3D Test C: static 72-block
and adaptive 72→16-block runs with transverse radiation variation. Native
and Lis FGMRES+MG agreed within `2.01e-16` and `1.02e-16`, respectively;
BiCGSTAB and Orthomin also passed the adaptive six-step comparison. Intel
MPI needed `MPICH_SKIP_MPICXX` where local OpenMPI used `OMPI_SKIP_MPICXX`.
The same adaptive Native/Lis FGMRES+MG case passed on two P-test-a nodes
with four ranks each; both final fields matched their one-node counterparts
bitwise. This validates one small cross-node path, not production scaling.
Another two-node static Test C with a central cuboid refined in all three
directions passed with 50 leaf blocks and `2.01e-16` Native/Lis field
difference. This adds a distinct coarse/fine geometry.
An experimental, default-off Test C callback option then allowed the same
central cuboid to coarsen 50→36 blocks. Native/Lis FGMRES+MG, Lis BiCGSTAB,
and Lis Orthomin passed six steps on two P-test-a nodes; Lis FGMRES+MG's
final field matched Native bitwise. This option is confined to the
verification problem generator.
Ranks with no local cells, other coarse/fine patterns, wider refinement,
and production 3D still require separate gates. Keep both AMR flags off for
production and do not infer a speed advantage from the current runs.
