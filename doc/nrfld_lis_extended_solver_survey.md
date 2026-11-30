# WOR-196/199: Lis 2.1.26 extended solver survey

## Scope and choice of methods

This work follows the WOR-195 Schur/operator audit, WOR-198 Lis source review,
the initial WOR-196 PoC, and WOR-199 serial/uniform-MPI connection. The
author requested that Draft PRs be deferred until the surrounding tasks are
complete; the earlier experimental PRs #5–#7 were closed **without merging**.
All source and local tests remain in independent worktree
`/home/kosuke/simulation/athena-wor199-lis-mpi-20261130`; WOR-114 and paper
worktrees were not modified.

The [Lis User Guide](https://www.ssisc.org/lis/lis-ug-en.pdf) and the pinned
2.1.26 `src/solver/lis_solver.c` method table identify `cgs`, `bicgstabl`,
`gpbicg`, `tfqmr`, `bicgsafe`, `idr1`, `idrs`, and `orthomin` in addition to
the already tested `gmres`, `fgmres`, and `bicgstab`. These eleven methods
are now selectable through `nrfld/lis_method` in the **opt-in** NR-FLD Schur
adapter. `bicgstabl` uses `-ell 2`, `idrs` uses `-irestart 2`, and Krylov
restart-capable methods use the existing restart parameter. Identity and
Jacobi are available for all. The existing Athena MG V-cycle remains allowed
only with Lis FGMRES, since the preconditioner may vary. CG and MINRES were
tested on the SPD toy problem but are not offered for the potentially
nonsymmetric real Schur system. No CSR assembly or mandatory Lis dependency
was introduced.

## Toy matrix-free survey

Run `make -C tst/nrfld_solver_poc CXX=mpicxx
LIS_PREFIX=/tmp/wor196-lis-install`, then:

```sh
python3 tst/nrfld_solver_poc/run_lis_solver_survey.py \
  --binary tst/nrfld_solver_poc/nrfld_solver_poc \
  --output tst/nrfld_solver_poc/results_solver_survey.csv
```

The survey runs every method in a separate MPI process at one and two ranks,
with none/Jacobi on a 12³ SPD diffusion problem and a nonsymmetric
diffusion+drift problem. Source of the exact solution and independent residual
is the existing WOR-196 PoC. The tested toy binary SHA256 was
`7da423cac6591f6b549b68cfdd1452102d6a6181bbd0494470597074a8783e82`.

| Method group | Expected successes | Observed limitation |
|---|---:|---|
| BiCGSTAB(l), GPBiCG, BiCGSafe, IDR(s), Orthomin | 40/40 | None in these small tests |
| CG, MINRES (SPD only) | 8/8 | Not validly generalized to nonsymmetric Schur |
| IDR(1) | 6/8 | Breakdown on the two-rank drift case, none and Jacobi |
| CGS | 4/8 | Drift: one-rank maxiter, two-rank breakdown |
| TFQMR | 4/8 | Drift: one-rank maxiter, two-rank breakdown |

Total: **62/72** combinations converged. Every non-success remains in
[`results_solver_survey.csv`](../tst/nrfld_solver_poc/results_solver_survey.csv),
with Lis status, true residual, solution error, iteration count, time, and
process exit code. Several CGS residuals grew very large; they must not be
described as near convergence. The earlier original three-method PoC still
passed 24/24, and the edge suite passed 26/26 after the survey option change.

## Actual 2-rank Newton–Schur survey

The opt-in adapter was tested with the same eleven methods, none/Jacobi, and
Lis FGMRES+MG on two distinct small NR-FLD problems, **23 combinations per
problem**. Each run had a separate output directory and a 20-second timeout;
the runner retained errors as rows rather than discarding them. Comparisons
used a no-Lis native FGMRES+MG full-domain reference. The analyzer required
all Newton solves to converge and the final per-variable field-scaled
difference to stay below `1e-10`. It recorded independently recomputed
global true Schur residuals from the adapter.

| Problem | Blocks | Result | Representative total inner iterations (none) | Maximum independent true Schur relative residual |
|---|---:|---:|---|---:|
| Coupled closed box, 2 steps | 2 | 23/23 PASS | GMRES 28; BiCGSTAB 28; GPBiCG 58; IDR(s) 42; FGMRES+MG 31 | 9.78e-9 |
| Uniform diffusion, 1 step | 8 | 23/23 PASS | GMRES 16; BiCGSTAB 12; BiCGSafe 11; IDR(s) 22; FGMRES+MG 9 | 8.68e-9 |

All 46 runs completed without solver failure. Toy drift failures did **not**
recur in these two real systems, so method behavior depends on the operator.
Conversely, two short real systems do not prove general robustness. Full rows
including Jacobi, Newton residual, field differences, solve seconds, and
rank-max RSS are in
[`wor199_real_solver_survey.csv`](../tst/nrfld_solver_poc/wor199_real_solver_survey.csv)
and
[`wor199_diff_solver_survey.csv`](../tst/nrfld_solver_poc/wor199_diff_solver_survey.csv).
The input for the latter adds full-domain double-precision HDF5 to the
existing diffusion input and uses 8-cubed MeshBlocks (input SHA256
`d064aad3572a8f8785df1067348e2335862eaa6683a1cf81457f7704a4cfed4a`).

The real runner is
[`run_wor199_real_solver_survey.py`](../tst/nrfld_solver_poc/run_wor199_real_solver_survey.py).
Its `--problem` and `--meshblocks` labels describe each input; it does not
change Athena++'s physical configuration. The runs used these binary SHA256
values:

| Problem | No-Lis reference | Lis binary |
|---|---|---|
| Coupled | `cfe2ce5852a167f7f22cda2e93754075e4f37204d58c25de0b1dabf5b7b32d7c` | `95b6c3570f8656ee2f9da16c4c5e3a2fa2f0400a87c36d91c15a6ba226580679` |
| Diffusion | `8b0ae9212edadb1aaf1ab07c8e801848c92c6f9ad1b8b42abff3635d2801fffd` | `21e189c77212dccdbbd2876e3126dd1da8a67e503862d25613c6cb17f2c50425` |

## Failure behavior and comparison cost

The 2-rank
[`wor199_mpi_failure_gate.py`](../tst/nrfld_solver_poc/wor199_mpi_failure_gate.py)
recorded eight expected failure outcomes: forced `LIS_MAXITER=4`, invalid
method, selecting Lis in a no-Lis build, and **test-only** rank-1 faults
after the solve, before and after a matvec boundary task, in a nonfinite
matvec output, and after an MG V-cycle. All
exited nonzero without finishing a cycle or timing out. The hooks are compiled
only with `NRFLD_LIS_TEST_HOOKS`. The post-solve fault proves the existing
all-rank status vote propagates a one-rank failure at that point. The four
callback faults exercise the new fatal-error path: an exception or invalid
callback state now logs `[LINEAR_LIS_CALLBACK_FATAL]` and calls `MPI_Abort`
in the opt-in Lis MPI build. Lis 2.1.26's USER callback return codes are
local to the caller; returning `LIS_FAILS` on one rank could let peers enter
a different collective. Abort avoids attempting to resume from an invalid
distributed solve and adds no collective to each matvec. The added pre-boundary
fault tests divergence at the entry to communication. The injected NaN was
detected before Lis used it. A failure inside an MPI
collective or a lost process is not covered by this test. The test-hook binary
SHA256 was
`4ac2f6fe82359852624579874d21b57c09b2c0f175786109b7c5c3fd00d87c00`.
The normal Lis MPI build SHA256 was
`5120505f47ecf91daca6824bc97c96fd4d37d0c7e0854bae3ba19af91186a731`.
An initial invalid-configuration trial emitted diagnostics but exited 0
because Athena++'s constructor exception handler returns 0. The opt-in Lis
configuration errors now use a direct nonzero exit, without modifying the
default solver paths. The full matrix is in
[`wor199_mpi_failure_results.csv`](../tst/nrfld_solver_poc/wor199_mpi_failure_results.csv).

For a limited timing/memory check, eight representative settings per problem
(native FGMRES+MG and seven Lis settings) ran **five repetitions each**:
80/80 PASS. GNU `/usr/bin/time` wrapped each MPI rank; the CSV stores the
maximum per-rank elapsed time, CPU time, and process peak RSS. Medians and
ranges are in
[`wor199_repeat_benchmark_summary.csv`](../tst/nrfld_solver_poc/wor199_repeat_benchmark_summary.csv),
with raw runs in
[`wor199_repeat_benchmark_runs.csv`](../tst/nrfld_solver_poc/wor199_repeat_benchmark_runs.csv).
The full application elapsed medians were about 0.38–0.45 seconds, while
the Lis linear-solve times summed within each run were about 0.001–0.012
seconds. MPI startup,
I/O, and short-run noise dominate the application timing; there is **no
defensible speed ranking** from these measurements. Rank-max peak RSS was
roughly 34–35 MiB for the coupled case and 44 MiB for diffusion across
native and Lis; these short high-water marks do not establish a production
memory advantage.

## Next gate

Keep native FGMRES+MG as the robustness reference. BiCGSTAB, BiCGSTAB(l),
BiCGSafe, and Orthomin are reasonable candidates for longer fixed-operator
tests because they passed both toy and real cases; this is a selection for
further testing, not a default change. IDR(s) also passed but took more inner
iterations in these real cases. CGS, TFQMR, and IDR(1) need targeted
stability studies before recommendation because the toy drift failures were
real. The follow-up [verification and AMR gate](nrfld_lis_verification_amr_gate.md)
passed 20/20 comparisons across coupling, diffusion, Marshak, shock tube,
and static-AMR C3; C1/C3 and split static-AMR restart checks also passed
under an explicit experimental flag. A six-step adaptive coarsening case
passed 4/4 native/Lis comparisons under two default-off flags, including
bitwise Lis FGMRES+MG direct/restart agreement. A four-rank follow-up also
passed a controlled 4→18→4-block refinement/coarsening restart path.
The XD2000 eight-rank small 3D Test C passed static FGMRES+MG and adaptive
FGMRES+MG, BiCGSTAB, and Orthomin comparisons.
The adaptive FGMRES+MG case also passed on two P-test-a nodes with bitwise
one-node/two-node final-field agreement. A two-node static central-cuboid
refinement case with coarse/fine faces in all three directions also passed.
With an opt-in Test C callback, the central cuboid also passed an adaptive
50→36-block two-node comparison for Native FGMRES+MG and Lis FGMRES+MG,
BiCGSTAB, and Orthomin.
Wider AMR/SMR configurations,
other refinement criteria, zero-local-block ranks, production 3D
performance, and failures amid active MPI communication remain unvalidated.
