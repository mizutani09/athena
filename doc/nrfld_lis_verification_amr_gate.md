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
test establishes **one small controlled coarsening path**. A follow-up
four-rank run reproduced its final field bitwise, both across Native/Lis and
against the two-rank result. A separate run started from a four-block coarse
checkpoint at cycle 1; changing only `problem/test_regrid_cycle=3` on restart
caused refinement to 18 level-0/1 blocks at cycle 2 and coarsening back to
four blocks at cycle 4. Native and Lis FGMRES+MG each completed five linear
solves to cycle 6, with equal topology, time, and bitwise equal final fields.
The four-rank results and exact residuals are in
[`wor197_followup_amr.csv`](../tst/nrfld_solver_poc/wor197_followup_amr.csv).

An eight-rank attempt at the same coarsening case reached cycle 2, then
Athena++'s `CalculateLoadBalance` rejected four MeshBlocks for eight ranks.
It failed **before** the Lis adapter could be exercised; this is a native
Mesh limitation, not evidence of a Lis-only failure. No zero-local-block
execution was established. These results cover only one refinement criterion
and one coarse/fine topology. Other refinement/repartition patterns, SMR
production behavior, and larger 3D performance remain untested. Keep both
flags off in production and retain native FGMRES+MG as the reference until
those gates are addressed.

## XD2000 small 3D MPI gate

The isolated source archive from commit `b99aa1a5f` and Lis 2.1.26 were
built on XD2000 with the local Intel MPI and parallel HDF5 modules. The
M-test-a build used job `352414`; its first opt-in Lis compile stopped at an
Intel MPI C++ binding conflict because the OpenMPI-specific
`OMPI_SKIP_MPICXX` macro does not apply there. Intel MPI's own `mpi.h`
requires `MPICH_SKIP_MPICXX`. The corrected M-debug job `352426` built Lis
and completed the static test. The first adaptive job `352427` rejected a
missing `mesh/numlevel` command-line parameter during Athena++ input
parsing. The corrected derived input and M-debug job `352428` completed.
These setup failures are retained as part of the portability record; they
were not solver convergence failures.

The XD Test C used 32×16×16 root cells, cubic 8³ MeshBlocks, a slab refined
across the full transverse domain, and `transverse_amplitude=0.02`. At
constant x and level, the initial radiation field varied by up to `0.0309`
across transverse blocks, so this is not a one-dimensional field copied
through a 3D mesh. Eight ranks on one node ran four static steps with 72
level-0/1 leaf blocks, then six adaptive steps on a separate input that
coarsened 72→16 blocks at cycle 3. Full independent checks are in
[`wor197_xd_amr.csv`](../tst/nrfld_solver_poc/wor197_xd_amr.csv).

| XD case | Solver | Solves / inner iterations | Max relative residual | Field difference vs native |
|---|---|---:|---:|---:|
| Static 3D, 8 ranks | Native FGMRES+MG | 4 / 26 | 9.16e-9 reported | 0 |
| Static 3D, 8 ranks | Lis FGMRES+MG | 4 / 26 | 9.16e-9 true | 2.01e-16 |
| Adaptive 3D, 8 ranks | Native FGMRES+MG | 6 / 31 | 9.66e-9 reported | 0 |
| Adaptive 3D, 8 ranks | Lis FGMRES+MG | 6 / 31 | 9.66e-9 true | 1.02e-16 |
| Adaptive 3D, 8 ranks | Lis BiCGSTAB+none | 6 / 63 | 9.62e-9 true | 1.24e-12 |
| Adaptive 3D, 8 ranks | Lis Orthomin+none | 6 / 105 | 7.44e-9 true | 1.26e-12 |
| Adaptive 3D, 8 ranks / 2 nodes | Native FGMRES+MG | 6 / 31 | 9.66e-9 reported | 0 |
| Adaptive 3D, 8 ranks / 2 nodes | Lis FGMRES+MG | 6 / 31 | 9.66e-9 true | 1.02e-16 |
| Static central cuboid, 8 ranks / 2 nodes | Native FGMRES+MG | 4 / 33 | 9.16e-9 reported | 0 |
| Static central cuboid, 8 ranks / 2 nodes | Lis FGMRES+MG | 4 / 33 | 9.16e-9 true | 2.01e-16 |
| Adaptive central cuboid, 8 ranks / 2 nodes | Native FGMRES+MG | 6 / 37 | 9.13e-9 reported | 0 |
| Adaptive central cuboid, 8 ranks / 2 nodes | Lis FGMRES+MG | 6 / 37 | 9.13e-9 true | 0 |
| Adaptive central cuboid, 8 ranks / 2 nodes | Lis BiCGSTAB+none | 6 / 83 | 8.72e-9 true | 4.54e-13 |
| Adaptive central cuboid, 8 ranks / 2 nodes | Lis Orthomin+none | 6 / 134 | 9.83e-9 true | 6.93e-13 |

The Lis adapter's summed solve seconds and rank-max peak RSS are in the CSV.
They were not collected under an identical per-rank measurement wrapper for
native and are not a speed or memory ranking. XD binary SHA256 values are
`114473a333f0ff590b7a1904f72a8ba09e76940bcd5eabca86f1e1e14425ca85`
(native) and
`eaa3c9dfd1531f4b971051762e7e717d0a5713dec5e5a7017ee35f094a93565a`
(Lis). The adaptive derived input SHA256 is
`57144c2e798bc1944284dc4522eb90f28af9e5c5bacde42017502cc08bd2873e`.
The static derived input SHA256 remains `3a8dea4d9e1ef2c16d61bec6d4382f7515efdce991867731707f10fab8485162`.
The exact batch recipes are
[`wor197_xd_static3d.sbatch`](../tst/nrfld_solver_poc/wor197_xd_static3d.sbatch)
and
[`wor197_xd_adaptive3d.sbatch`](../tst/nrfld_solver_poc/wor197_xd_adaptive3d.sbatch).
An 8-rank, two-node M-test-a follow-up (`352430`) was queued but had an
estimated start roughly 30 minutes later. It was canceled before allocation
or execution. `sbatch --test-only` showed immediate availability in P-test-a,
which has compatible x86_64 nodes. Job `352438` ran the same verified binaries
and input on `cnb516` and `cnb517` with four ranks per node, completed both
Native and Lis FGMRES+MG adaptive six-step runs, and exited 0. The topology,
time, six solve counts, and 31 total inner iterations matched the one-node
runs. Native and Lis final fields each matched their one-node counterpart
bitwise; within the two-node run Lis differed from Native by `1.02e-16`.
Thus one controlled cross-node correction-boundary/regrid path is validated.
Other node counts, MPI implementations, and production performance remain
untested. The exact recipe is
[`wor197_xd_adaptive3d_2node.sbatch`](../tst/nrfld_solver_poc/wor197_xd_adaptive3d_2node.sbatch),
submitted with `--partition=P-test-a --time=00:05:00`. The two distinct
compute hostnames are saved in
[`wor197_xd_2node_hosts.txt`](../tst/nrfld_solver_poc/wor197_xd_2node_hosts.txt).

To exercise coarse/fine faces along all three axes, a second P-test-a case
used 32×24×24 root cells and a central cuboid refinement region:
`x1=[0.25,0.75]`, `x2=x3=[0.25,0.5]`. The 36 root blocks yielded 34 coarse
and 16 fine leaves, **50 total**. An initial range `x2=x3=[0.125,0.375]`
overlapped two root blocks in each transverse direction, so job `352440`
produced the old 72-block topology despite completing normally; it was
discarded as a geometry gate. The corrected input (SHA256
`02ee039f6b19714bab831d0c13e695955a42a51cf7540762043d788b0672a3c2`)
ran as job `352446` on two P-test-a nodes. Both Native and Lis FGMRES+MG
completed four solves with 33 inner iterations, identical time and 50-block
topology, and a final field difference of `2.01e-16`. The maximum independent
Lis true relative Schur residual was `9.16e-9`. The recipe and host record
are
[`wor197_xd_static_cuboid_2node.sbatch`](../tst/nrfld_solver_poc/wor197_xd_static_cuboid_2node.sbatch)
and
[`wor197_xd_cuboid_2node_hosts.txt`](../tst/nrfld_solver_poc/wor197_xd_cuboid_2node_hosts.txt).

The adaptive Test C callback originally inspected only the x1 slab.
Consequently, an adaptive "cuboid" input without a callback change refined
**162** leaves across the entire transverse extent before coarsening to 36
root blocks (job `352448`); it completed but did not test the intended
central cuboid. The experimental problem generator now accepts
`problem/test_refine_cuboid=true` and explicit x2/x3 refinement bounds,
defaulting to the original x1-only behavior. The option changes only this
verification problem generator. A default-option native C3 ten-step rerun
matched the earlier final field and topology bitwise. On the corrected input, local four-rank
Native/Lis FGMRES+MG each completed six solves with 37 inner iterations,
and final fields differed by `2.02e-16`.

XD M-debug job `352449` rebuilt the isolated source with the modified
problem generator (file SHA256
`c53d862922d65eb0f3edeffe0d000faeafe4ae034dce9288396567cbe698e4ab`).
Its Native/Lis binary hashes are
`384ad11fd5e895fff3bccdd81314e6b2382450a0e665e919f33352d001a9cbd6`
and `d7987c7bce3071efdc1e6874341ed8c07bd31a318f53bba20abe5b5fb4942833`.
P-test-a job `352452` ran the corrected input (SHA256
`6420924ba9349281dad6c996c52ebb409037879ecb21c2d01f5a1435f8b088b7`)
on two nodes. The 50-block central cuboid coarsened to 36 root blocks at
cycle 3; Native FGMRES+MG and three Lis methods all completed six solves.
Lis FGMRES+MG matched Native's final field bitwise on XD, and the local
four-rank versus XD final fields differed by at most `2.03e-16` for the
matching methods. The exact build/run scripts and host record are
[`wor197_xd_cuboid_build.sbatch`](../tst/nrfld_solver_poc/wor197_xd_cuboid_build.sbatch),
[`wor197_xd_adaptive_cuboid_2node.sbatch`](../tst/nrfld_solver_poc/wor197_xd_adaptive_cuboid_2node.sbatch),
and
[`wor197_xd_adaptive_cuboid_hosts.txt`](../tst/nrfld_solver_poc/wor197_xd_adaptive_cuboid_hosts.txt).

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
The four-block coarse restart seed SHA256 was
`4737cc72b1f3e83feca21d0038d4fc3b378500893c5811cc0817a1734e7d446d`.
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

For the four-rank refinement follow-up, run the coarse seed to `time/nlim=1`
with native FGMRES, then restart its cycle-1 `.rst` with
`problem/test_regrid_cycle=3 time/nlim=6`. Select native FGMRES or Lis
FGMRES+MG on the restart command; Lis also needs both AMR flags. The common
seed means both continuations start from exactly the same checkpoint. For
the four-rank coarsening comparison, use the original adaptive input and
both AMR flags for Lis. The eight-rank baseline rejection uses that same
input and native FGMRES; it has only four blocks after coarsening, so
Athena++ rejects the layout at cycle 2 before a solver can run again.

For rank-max time/RSS, wrap each rank as in
[`wor199_repeat_benchmark.py`](../tst/nrfld_solver_poc/wor199_repeat_benchmark.py).
Analyze the resulting directories with
[`analyze_wor199_verification_matrix.py`](../tst/nrfld_solver_poc/analyze_wor199_verification_matrix.py),
[`analyze_wor199_physical_checks.py`](../tst/nrfld_solver_poc/analyze_wor199_physical_checks.py),
[`analyze_wor197_static_amr.py`](../tst/nrfld_solver_poc/analyze_wor197_static_amr.py),
[`analyze_wor197_dynamic_amr.py`](../tst/nrfld_solver_poc/analyze_wor197_dynamic_amr.py),
[`analyze_wor197_followup_amr.py`](../tst/nrfld_solver_poc/analyze_wor197_followup_amr.py),
and
[`analyze_wor199_shock_repeats.py`](../tst/nrfld_solver_poc/analyze_wor199_shock_repeats.py).
