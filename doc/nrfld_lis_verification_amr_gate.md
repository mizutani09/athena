# WOR-197/199: verification cases and AMR Lis gates

## Scope

This is a local, isolated 2-rank experiment from
`exp/wor199-lis-mpi-20261130`. It uses Lis 2.1.26 as an optional NR-FLD
Newton–Schur Krylov backend. No WOR-114 paper source or run was changed.
Native MG, FGMRES+MG, and uniform PCG defaults and stopping rules are
unchanged. Earlier Draft PRs #5–#7 remain closed; no replacement PR was
created.

The four verification problems are the repository's `nrfld_couple`,
`nrfld_diff`, `nrfld_marshak`, and `nrfld_shock_tube` problem generators.
For each, native FGMRES+MG, Lis FGMRES+MG, Lis BiCGSTAB without a
preconditioner, and Lis Orthomin without a preconditioner ran to the same
end condition. All 16 passed the Newton convergence, solver residual,
finite field, topology, and native field-difference gates. The same four
methods passed the 10-step static-AMR C3 gate: **20/20** total. Complete
per-run results, including iterations, residual, rank-max wall/RSS, and
field difference, are in
[`wor199_verification_matrix.csv`](../tst/nrfld_solver_poc/wor199_verification_matrix.csv).
Lis residuals in that table are independently recomputed global true
Schur residuals; native FGMRES residuals are its existing reported values.

| Problem | Cells and blocks | End condition | Largest Lis field difference vs native |
|---|---|---|---:|
| Coupling | 8³, eight 4³ blocks | 20 steps | 0 |
| Gaussian diffusion | 16³, eight 8³ blocks | 20 steps, t=0.0290474 | 2.23e-11 |
| Marshak wave | 64×8×8, eight 8³ blocks | 34 steps, t=0.102 | 1.32e-16 |
| Shock tube | 64×8×8, eight 8³ blocks | 1331 steps, t=0.1 | 5.34e-15 |
| Static AMR C3 | 18 leaf blocks, levels 0/1 | 10 steps | 3.31e-12 |

The transverse 8×8 mesh keeps cubic cells and cubic MeshBlocks and preserves
periodic transverse boundaries. The x1 resolution and physical end time
remain the verification case values. An initial 64×32×32 Marshak trial
reached 31/34 steps before a 120-second local timeout while a build was
also running; this was a resource limit, not a Lis convergence failure.
The thin-domain test does **not** replace the paper's full-width,
multi-resolution verification.

The coupling case's 20-step Schur RHS was zero in the recorded linear
solves. It checks the end-to-end pathway and coupling ODE, but gives no
Krylov discrimination. Diffusion, Marshak, shock tube, and C3 AMR have
nonzero linear solves.

## Physical checks

The existing validation formulas were reused. The thresholds below are
small-grid regression gates, not publication accuracy claims. Full rows
are in
[`wor199_verification_physics.csv`](../tst/nrfld_solver_poc/wor199_verification_physics.csv).

| Check | Measured | Gate |
|---|---:|---:|
| Coupling gas energy vs ODE, relative L1 | 1.20e-6 | 5e-3 |
| Diffusion radiation vs Gaussian at t=0.0290474, relative L1 | 1.32e-2 | 5e-2 |
| Marshak u vs Robin wave at τ=0.0102, relative L1 | 1.50e-2 | 2e-1 |
| Marshak v vs Robin wave at τ=0.0102, relative L1 | 3.14e-2 | 2e-1 |
| Shock tube nonfinite/nonpositive thermodynamic cells | 0 | 0 |

The shock tube used strict Newton backward-error convergence to t=0.1.
Its final native/Lis fields agreed to at most 5.34e-15 under the
per-variable scale. A fresh comparison with the cached high-resolution
Rad-EOS reference was not performed because that reference cache was not
present locally; the result is a solver-regression comparison, not a new
independent shock-tube validation.

## Static and adaptive AMR decisions

`nrfld/lis_allow_static_amr` defaults to `false`. Setting it to `true`
permits Lis on a non-adaptive multilevel mesh. Adaptive regridding additionally
requires `nrfld/lis_allow_adaptive_amr=true`, also defaulting to `false`.
The local packing still follows
Athena++'s current `vmg_` MeshBlock order; the existing correction boundary
task handles coarse/fine ghost exchange. The adapter rebuilds the packing
each solve and computes a global true residual. This adds no new public
vector library or level-specific indexing layer.

The baseline Test C matrix-free operator passed native linearity checks:
additivity 2.88e-16 and homogeneity 6.10e-16. C1 (constant density) and
C3 (1.15 density contrast) each passed native/Lis one-step comparisons.
C3 also passed 10 direct steps with Lis FGMRES+MG, BiCGSTAB, and Orthomin.
The FGMRES+MG final field was bitwise equal to native; the other two differed
by at most 3.31e-12. The 18-block level-0/1 topology and final times matched.
Splitting C3 into five steps, checkpoint, and five resumed steps produced
bitwise identical final fields and topology for native and Lis. Five detailed
comparisons are in
[`wor197_static_amr_gate.csv`](../tst/nrfld_solver_poc/wor197_static_amr_gate.csv).
With `lis_allow_static_amr=false`, static C3 selection exited nonzero before
a cycle. The valid adaptive input based on
`athinput.nrfld_fgmres_amr_restart` ran six steps with native FGMRES,
including a regrid from 18 level-0/1 blocks to four level-0 blocks. With
only `lis_allow_static_amr=true`, Lis exited nonzero before a cycle. Enabling
both experimental flags allowed Lis FGMRES+MG, BiCGSTAB without
preconditioning, and Orthomin without preconditioning to complete the same
six steps. All three retained the native final topology and time, and their
final fields differed from native by at most `1.11e-12`. The maximum
independent true relative Schur residual was `9.77e-9`. Direct versus
cycle-2 checkpoint/restart fields were bitwise equal for both native and
Lis FGMRES+MG. Detailed results are in
[`wor197_dynamic_amr_gate.csv`](../tst/nrfld_solver_poc/wor197_dynamic_amr_gate.csv).

| Method | Linear solves | Inner iterations | Max relative residual | Native field difference | Direct/restart difference |
|---|---:|---:|---:|---:|---:|
| Native FGMRES+MG | 6 | 30 | 8.06e-9 (reported) | 0 | 0 |
| Lis FGMRES+MG | 6 | 30 | 8.06e-9 (true) | 0 | 0 |
| Lis BiCGSTAB+none | 6 | 58 | 9.76e-9 (true) | 1.10e-12 | — |
| Lis Orthomin+none | 6 | 91 | 7.07e-9 (true) | 5.83e-13 | — |

An earlier adaptive attempt without `mesh/numlevel` stopped in Athena++'s
Mesh constructor and was discarded as an invalid test input. The successful
test establishes **one small controlled coarsening path**, not arbitrary
refinement/repartition or AMR/SMR production readiness. Zero-local-block
ranks, other coarse/fine topologies, and full 3D performance remain
untested. Keep both flags off in production and retain native FGMRES+MG as
the reference until those gates are addressed.

## Failure and performance limits

The two-rank MPI failure gate now has **8/8** expected outcomes. A new
test-only rank-1 fault immediately before correction boundary exchange
called `MPI_Abort` and stopped both ranks without timeout. It tests a rank
divergence at the entry to communication. A rank-1 NaN injected into the
matrix-free output was detected and aborted before Lis used it. The adapter
also checks the Schur RHS, USER diagonal and matvec input/output, and MG
input/output for nonfinite values. A fault inside an active MPI
collective or hardware process loss remains outside this local test.

The long shock-tube runs were repeated sequentially, twice per backend,
without overlapping test jobs. Rank-max wall was 41.21 and 47.98 seconds
for native, 40.94 and 51.46 seconds for Lis FGMRES+MG. Rank-max peak RSS
was about 43.0–43.1 MiB native and 43.5 MiB Lis. See
[`wor199_shock_timing_repeats.csv`](../tst/nrfld_solver_poc/wor199_shock_timing_repeats.csv).
The variation is larger than the backend difference; there is no defensible
speed advantage from two samples. Full-domain shock-tube and larger MPI
performance gates remain future work.
The final Lis build with nonfinite checks (`55b7480594f5be8d0b4d2a3a9bcc8088f08ef175f002ee5b7c040a8fafa7fe8a`)
also completed the 1331-cycle shock tube to t=0.1. Its field difference
from native was `3.20e-15`; rank-max wall was 40.94 seconds and rank-max
RSS was 43.69 MiB in this single additional run. The two-repeat table above
was measured before the added finite-value checks.

## Reproduction

Generate the four derived inputs without editing the originals:

```sh
python3 tst/nrfld_solver_poc/materialize_wor199_verification_inputs.py \
  --output-dir /tmp/wor199-inputs
```

The exact derived input SHA256 values in this run were: couple
`0f506b8fdcb09593922af1670514132e702680f27aad876ee49906b863161976`,
Marshak `664744ef71e6d181dc96668f9bdcfbfda8aa46a7470c7ee3e31918058394b740`,
shock `99645c1434fb66de8482a12c0aa83f912c40b742b871daba26000c471db4fc88`,
static AMR `3a8dea4d9e1ef2c16d61bec6d4382f7515efdce991867731707f10fab8485162`.
The adaptive input SHA256 was
`4909d9385198cf50734384a5e7c82419b8c26d3d6ad94d15ff51e78726f6a726`.
The diffusion input is the committed
[`athinput.wor199_uniform_diff_survey`](../tst/nrfld_solver_poc/athinput.wor199_uniform_diff_survey).

Build each problem generator separately with `-nrmgfld -hdf5 -h5double
-mpi --ccmd=mpicxx`; Marshak additionally needs
`--eos=general/marshak`, shock uses `--eos=adiabatic`. For Lis, also pass
`--include=/tmp/wor196-lis-install/include`,
`--lib_path=/tmp/wor196-lis-install/lib`, `--lib=lis`, and
`--cflag=-DNRFLD_LIS_MPI -DOMPI_SKIP_MPICXX`; then `make clean && make -j8`.
The four native/Lis SHA256 binary pairs were:

| Generator | Native | Lis |
|---|---|---|
| couple | `6aea3f1e16b31c3ca9373e01533550d2ce661d9953531a6fd5aecb3f2ff4dc11` | `949bfc8b31905c655347308338779c72560273e9dd1d6bc278c0b3bee9768c62` |
| diff | `8b0ae9212edadb1aaf1ab07c8e801848c92c6f9ad1b8b42abff3635d2801fffd` | `5120505f47ecf91daca6824bc97c96fd4d37d0c7e0854bae3ba19af91186a731` |
| marshak | `de6b034ea2ad02411f44db77fdabfc1a3f15192c0aec37aba204963543e9da53` | `8a5421b7546987e1679c3320e27acdbe4e7389d771f6b763b2583aa03f211cbf` |
| shock | `62427bcb7eec8db92fdce1646bd7a150bbeaaaba905e0973fab6eec13093241c` | `d373661704e630a236594d84466ed773050815d7277280cc1d2ecfbfc4c0f606` |
| static/adaptive AMR | `40dff4b2ec8a894e0ed2961f6724f4dab4ca9989fd459dcade21cb4e5c0fc012` | `4156f1208e233ec70e4dffe7bd7fb84da64865510f716e638d40e7d15d9adc9b` |

The C1, C3 one-step, solver-variant, and restart records used the earlier
static-AMR Lis binary `406113d7b822014db5b53c86e00cf3387e33a72cfbcfbbffe53de37a23ec33ed`.
The final listed build includes an all-rank unsupported-layout vote,
nonfinite input/output checks, and the explicit adaptive gate; its ten-step
C3 result was rerun and unchanged.
The disabled-flag rejection was rerun after the all-rank vote was added.
The same final source also built without Lis (SHA256
`fb886e58158afe9851335eecbb1e21f3111e85e970ffe9ae3b801aec166b067d`);
a two-rank, eight-block diffusion step with native FGMRES+MG completed with
five and four inner iterations and maximum reported residual `1.40e-10`.

Use `mpirun -np 2`, a unique `-d` directory per run, and these runtime
overrides. Native uses `nrfld/linear_solver=fgmres`; Lis uses
`nrfld/linear_solver=lis_user`, `nrfld/lis_method={fgmres,bicgstab,orthomin}`,
and `nrfld/lis_preconditioner=mg_vcycle` only for FGMRES, otherwise `none`.

| Case | Additional overrides |
|---|---|
| couple | `mesh/nx1=8 mesh/nx2=8 mesh/nx3=8 meshblock/nx1=4 meshblock/nx2=4 meshblock/nx3=4 time/nlim=20` |
| diff | `time/nlim=20 output6/dcycle=20` |
| Marshak | `mesh/nx1=64 mesh/nx2=8 mesh/nx3=8 mesh/x2min=0 mesh/x2max=0.625 mesh/x3min=0 mesh/x3max=0.625 meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8 output3/x2_slice=0.3125 output3/x3_slice=0.3125 output4/x2_slice=0.3125 output4/x3_slice=0.3125 time/nlim=34 time/tlim=0.102 output4/dcycle=34` |
| shock | `mesh/nx2=8 mesh/nx3=8 mesh/x2max=0.125 mesh/x3max=0.125 meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8 output2/x2_slice=0.0625 output2/x3_slice=0.0625 output3/x2_slice=0.0625 output3/x3_slice=0.0625 output4/dcycle=1000 time/nlim=-1 time/tlim=0.1` |
| static AMR C3 | `time/nlim=10 output2/dcycle=10` |
| adaptive AMR | `time/nlim=6 nrfld/lis_allow_static_amr=true nrfld/lis_allow_adaptive_amr=true` for Lis; native needs neither Lis flag |

For rank-max time/RSS, wrap each rank as in
[`wor199_repeat_benchmark.py`](../tst/nrfld_solver_poc/wor199_repeat_benchmark.py).
Analyze the resulting directories with
[`analyze_wor199_verification_matrix.py`](../tst/nrfld_solver_poc/analyze_wor199_verification_matrix.py),
[`analyze_wor199_physical_checks.py`](../tst/nrfld_solver_poc/analyze_wor199_physical_checks.py),
[`analyze_wor197_static_amr.py`](../tst/nrfld_solver_poc/analyze_wor197_static_amr.py),
[`analyze_wor197_dynamic_amr.py`](../tst/nrfld_solver_poc/analyze_wor197_dynamic_amr.py),
and
[`analyze_wor199_shock_repeats.py`](../tst/nrfld_solver_poc/analyze_wor199_shock_repeats.py).
