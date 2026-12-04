# WOR-196/199: preconditioners and an eight-times-larger Schur problem

> 2026-12-02追記: 以下はCSR実験経路を追加する前のUSER実験記録。
> 実Schur系でのCSR ILU/SSOR/SA-AMG比較は
> [新しい前処理レポート](nrfld_lis_real_schur_preconditioners_20261202.md)を参照。
> MG付きGMRES/BiCGSTABも後続の明示的な実験フラグでは試験した。

## Scope and source constraints

This study uses the isolated `exp/wor199-lis-mpi-20261130` branch. It does
not change the default NR-FLD solver or the WOR-114 paper worktree. The
actual NR-FLD Schur solve retains Athena++'s matrix-free USER matvec, owned
cell layout, correction-boundary communication, and independent true
residual. The current adapter exposes identity, diagonal Jacobi, and the
existing Athena++ MG V-cycle; only Lis FGMRES may use the latter because
its action can vary.

The [Lis 2.1.26 User Guide](https://www.ssisc.org/lis/lis-ug-en.pdf)
lists Jacobi, ILU(k), SSOR, Crout ILU, ILUT, SA-AMG, and MFAMG. Its MFAMG
section explicitly allows a USER matrix in serial but requires CSR in MPI.
The [tagged source](https://github.com/anishida/lis/tree/2.1.26) implements
USER row access for some serial row-based preconditioners. The present
Athena++ adapter provides a diagonal callback but **no row callback or
CSR assembly**, so its ILU/AMG options cannot be inferred from a toy result.
We tested them in the separate WOR-196 stencil PoC, which can expose either
serial USER rows or an explicit CSR matrix. The standalone CSR build and its
setup time are included in the comparison. These source and test constraints
are the reason for keeping row-based methods outside the real Schur adapter
for now, rather than silently substituting a different operator.

## Larger real Newton–Schur case

The previous adaptive central-cuboid problem had a 32×24×24 root grid,
50 refined leaf blocks initially and 36 after regridding. Here the same
physical setup and cubic 8³ MeshBlocks use a **64×48×48 root grid**, giving
**400→288 leaf blocks** and eight times as many owned cells. There are six
time steps and six Newton/linear solves. The input is
[`athinput.wor197_cuboid_large`](../tst/nrfld_solver_poc/athinput.wor197_cuboid_large)
(SHA256 `275b2087174a0daaf697394aa913b408020cca352911f8c87e31dfe6b6a157e0`).
Native FGMRES+MG is the reference. Every successful Lis run matched its
final time and topology, had six converged Newton solves, independent true
Schur relative residual ≤1e-8, and final field scaled difference ≤1e-10.

On XD2000 P-test-a, two nodes with four ranks each ran nine representative
settings **three times each; 27/27 passed**. GNU time wrapped each MPI rank.
The wall and RSS values below are medians of the rank maxima across three
runs. Lis solve time includes its preconditioner creation and Krylov solve;
application wall also includes MPI startup, field output, and other NR-FLD
work. Native has no matching internal Lis timer.

| Solver / preconditioner | Six-solve iterations | Lis solve sum (s) | Rank-max wall (s) | Wall range (s) | Rank-max RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| Native FGMRES + MG, 2+2 | 42 | — | 9.65 | 8.88–9.65 | 628.5 |
| Lis FGMRES + none | 189 | 0.533 | 7.24 | 7.18–7.24 | 621.9 |
| Lis FGMRES + Jacobi | 210 | 0.616 | 7.40 | 7.35–7.43 | 622.6 |
| Lis BiCGSTAB + none | 117 | 0.544 | 7.25 | 7.18–7.28 | 621.9 |
| Lis FGMRES + MG, red-black 1+1 | 51 | 0.871 | 7.62 | 7.59–8.25 | 623.2 |
| Lis FGMRES + MG, red-black 2+2 | 42 | 1.069 | 7.86 | 7.71–8.44 | 621.1 |
| Lis FGMRES + MG, plain Jacobi 2+2 | 45 | 0.764 | 7.53 | 7.48–9.32 | 622.9 |
| Lis FGMRES + MG, double Jacobi 2+2 | 38 | 1.007 | 8.33 | 7.74–8.38 | 624.3 |
| Lis FGMRES + MG, two V-cycles | 34 | 1.645 | 8.34 | 8.31–8.44 | 626.0 |

The table is a *small two-node comparison*, not a production scaling result.
It shows the tradeoff between stronger preconditioning and work per Krylov
iteration: two V-cycles reduced the total from 42 to 34 iterations but took
longer than one V-cycle in both solve time and whole-run wall. The standard
MG setting reproduces native's 42 iterations, with final field differences
at floating-point roundoff. Jacobi increased FGMRES's count from 189 to 210
on this case. The no-preconditioner FGMRES and BiCGSTAB runs had similar
whole-run wall despite different iteration counts, because each iteration
does different work and much of this short application run is outside Lis.

The initial one-off XD runs of plain/double Jacobi smoothing took 56/62 s,
but the three-run medians were 7.53/8.33 s. That anomaly did not reproduce;
we do **not** attribute it to those smoothing algorithms. Increasing
red-black smoothing to 3+3 timed out before its first linear solve on the
large case (local four ranks at 180 s, XD eight ranks at 90 s), and a
50-block one-step local check also timed out at 30 s. This setting is not
classified as converged or recommended; the cause needs profiling before
another long run. An initial two-V-cycle command-line attempt failed at
parameter parsing because Athena++ only accepts overrides for keys already
present in the input. The corrected input explicitly declares
`fgmres_mg_vcycles=2` and passed locally and on XD. Those configuration
failures remain in the raw CSVs so they cannot be mistaken for solver
breakdown.

Raw local and XD single-run rows are
[`wor197_large_preconditioner_local4.csv`](../tst/nrfld_solver_poc/wor197_large_preconditioner_local4.csv),
[`wor197_large_preconditioner_2vc_local4.csv`](../tst/nrfld_solver_poc/wor197_large_preconditioner_2vc_local4.csv),
and [`wor197_large_preconditioner_xd8.csv`](../tst/nrfld_solver_poc/wor197_large_preconditioner_xd8.csv).
The [27 repeated runs](../tst/nrfld_solver_poc/wor197_large_pc_repeat_runs.csv)
and [median/range table](../tst/nrfld_solver_poc/wor197_large_pc_repeat_summary.csv)
are the timing evidence. XD jobs `352463`, `352464`, and `352466` used the
batch scripts in the same directory. They completed without changing any
existing queued job or paper source.

## Separate Lis preconditioner probe: 7-point toy

The PoC retains the original matrix-free matvec and independently computes
`||b-Ax||/||b||` and known-solution error. For this survey only, the exact
field includes a deterministic spatially mixed component, so the SPD RHS
does not sit in just two Laplacian eigenmodes. The serial USER variant
provides a seven-point row callback; its rows are checked against the
matrix-free product. The CSR variant explicitly assembles the **same** rows
and records assembly time. Both 24³ and 32³ grids, SPD diffusion and
non-symmetric diffusion+drift, FGMRES and BiCGSTAB were tested.

Representative **32³ diffusion+drift, FGMRES** results follow. Timings are
single short runs and should be read as setup/solve magnitudes, not a stable
ranking. `CSR setup` is separate from the Lis solve timer. The serial USER
version has no explicit CSR storage.
For the two-rank toy, the CSR setup marker is from rank 0 while Lis solve
time is the maximum over ranks; their sum is an indicative cost, not a
rank-max whole-process timer. Each preconditioner is launched in a separate
process to keep its high-water RSS independent of other choices.

| Lis preconditioner | Serial USER iterations | Serial CSR iterations | CSR setup (s) | CSR Lis solve (s) | Serial CSR peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| none | 151 | 151 | 0.024 | 0.157 | 37.4 |
| Jacobi | 151 | 151 | 0.017 | 0.157 | 37.9 |
| ILU(k=0) | 23 | 23 | 0.015 | 0.059 | 43.7 |
| SSOR | unavailable | 25 | 0.016 | 0.040 | 40.2 |
| ILUT | 18 | 18 | 0.019 | 0.053 | 44.7 |
| Crout ILU | 19 | 19 | 0.021 | 0.049 | 45.6 |
| MFAMG | 18 | 18 | 0.016 | 0.065 | 42.9 |

The exact values, true residual, relative solution error, and failures are
in the [24³ USER](../tst/nrfld_solver_poc/wor196_preconditioner_toy24.csv),
[32³ USER](../tst/nrfld_solver_poc/wor196_preconditioner_toy32.csv),
[24³ CSR](../tst/nrfld_solver_poc/wor196_preconditioner_csr_toy24.csv),
[32³ CSR](../tst/nrfld_solver_poc/wor196_preconditioner_csr_toy32.csv),
and [32³ two-rank CSR](../tst/nrfld_solver_poc/wor196_preconditioner_csr_toy32_mpi2.csv)
tables. The tested baseline Lis library was built **without** `USE_SAAMG`;
that option returned a successful solve on two-rank CSR but was an identity
fallback, not an active AMG test. Serial CSR SA-AMG was rejected because
that implementation requires at least two MPI ranks. This distinction is
recorded as `preconditioner_active=false` in the CSVs. SSOR was rejected on
the USER shell but passed with explicit CSR. MFAMG required a supplied
constant near-nullspace vector; it passed on serial USER and CSR and on
two-rank CSR. The 32³ two-rank CSR table also shows localized ILU requiring
more iterations than serial ILU, consistent with the Lis guide's MPI
limitation. None of these toy rows establish a speedup for the actual
NR-FLD Schur operator.

To test **active** SA-AMG rather than that identity fallback, a second,
isolated Lis 2.1.26 build used `--enable-saamg --enable-mpi` and had
`USE_SAAMG=1` in its installed configuration. GCC 15 needed
`CFLAGS='-O2 -std=gnu17'`; the legacy Fortran MPI calls needed
`FFLAGS`/`FCFLAGS='-O2 -fallow-argument-mismatch'`. This build did not
replace the Athena++ Lis dependency. With two-rank CSR and SA-AMG's
non-symmetric option enabled for diffusion+drift, all eight solves across
24³/32³ and FGMRES/BiCGSTAB passed the independent residual and known
solution checks:

| Grid | Problem | FGMRES iterations | BiCGSTAB iterations | Peak rank RSS (MiB) |
|---|---|---:|---:|---:|
| 24³ | SPD diffusion | 9 | 5 | 24–25 |
| 24³ | diffusion+drift | 8 | 4 | 32 |
| 32³ | SPD diffusion | 9 | 5 | 34–35 |
| 32³ | diffusion+drift | 8 | 4 | 59 |

The [24³ active-SA-AMG CSV](../tst/nrfld_solver_poc/wor196_preconditioner_saamg_active24_mpi2.csv)
and [32³ active-SA-AMG CSV](../tst/nrfld_solver_poc/wor196_preconditioner_saamg_active32_mpi2.csv)
include setup, solve time, true residual, and error. On 32³
diffusion+drift, active SA-AMG reduced FGMRES from the unpreconditioned
151 iterations to 8, but peak rank RSS rose from about 27 to 59 MiB.
The first active run left the asymmetric option at its default symmetric
setting: SPD converged, but diffusion+drift reached the 1000-iteration
limit with true residual above one. Setting `-saamg_unsym true` for that
problem resolved the failure. This is a configuration-sensitive result,
not evidence that SA-AMG is robust on the real Newton–Schur matrix.
The isolated SA-AMG library SHA256 was
`643ccd7e749c96989fb92c92e4d9022a72afdd19c5c8445671ebc1e894c95815`;
the corresponding toy executable was
`d416513027ab6857ee97ace0d884a8f0f03d5d31a4d8c422c6df91546f4a60b4`.
The library came from the Lis 2.1.26 tarball with SHA256
`86619faf58abeb51457c8e7730e428979333a25af4c47966aa9cf66725d053fa`.
It was configured with `CC=mpicc FC=mpifort F77=mpifort` and the flags above;
the toy executable linked Lis plus OpenMPI's Fortran MPI libraries and
`libgfortran`. The initial active-SA-AMG trial with default symmetric
coarsening is retained in its `/tmp/wor196-pc-saamg-active32-mpi2` log;
the committed CSVs are the corrected non-symmetric-option runs.

## Design decision

Retain the existing MG V-cycle as the first real-Schur preconditioner to
adjust. The 1+1 variant is a reasonable lower-cost experiment, while 2+2
remains the robustness reference; two V-cycles are stronger but not faster
here. Keep identity and Jacobi as diagnostic baselines. ILU/SSOR/MFAMG are
worth a later *uniform-grid* Schur CSR prototype only if the cost of
assembling rows, rebuilding factors at each Newton step, and the loss of
matrix-free MPI/AMR simplicity are measured alongside Krylov iterations.
There is no basis yet to expose them as production NR-FLD options. Adaptive
AMR flags remain default-off, and WOR-197's wider AMR/SMR and production 3D
gates remain separate.
