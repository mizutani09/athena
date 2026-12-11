# WOR-216: fully three-dimensional fixed-SMR diffusion matrix

## Scope and provenance

This verification extends the 2026-12-10 planar rotation matrix. It uses the
same periodic Cartesian domain, cubic cells and MeshBlocks, fixed diffusion
coefficient, solver, backward-Euler time sequence, and cell-average reference.
The publication solver is based on commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, src tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`. The execution source is the
verification-only commit `d9331f38614f123f88246ac4919e6206c7170ecb`,
src tree `5845c84a1ec42680a3df930ef2ad202994a5846b`. Its changes add the
test pgen and read-only face diagnostics; the production FLD algorithm and
defaults are unchanged. Local and XD binaries have SHA-256
`a494f6beec3ae212ee971984eda0c5ed45a69d4851d14ffb684b6152bc2f9647`
and `1a62404e8932666a50f38e4ba31354ef4e9f72682184999748c98626e860f698`,
respectively. The analysis and orchestration scripts are on branch
`codex/wor216-rotation-matrix-20261210`.

## Mathematical setup

For each direction the initial radiation energy is the exact cell average of

\[E_r(\boldsymbol{x},0)=1+0.05\cos(2\pi\sum_d n_d x_d/L_d).\]

The length tuple is a permutation of `(1, 1.75, 1.75)`; the mode tuple has
`+1` on the short primary axis and `±1` on each long transverse axis. These
choices give twelve distinct signed modes. Each has nonzero gradients in all
three directions. The angle to the primary axis is
`atan(sqrt(2)*4/7)=38.942441°`. This is the reusable-grid extension the
author selected; it is distinct from the planar near-30° matrix. Rotation
and reflection are tested through permutations/sign changes of the complete
box, mode, and slab normal. The equality comparison is between physically
identical discrete problems after this mapping.

For each mode one uniform grid and three central-half fixed slabs with
tangential reconstruction on/off are used: `12×(1+3×2)=84` conditions per
complete root resolution. The coarse-to-fine ratio is two, finest cells per
unit primary length are `2N`, and the coarse-fine faces are at 0.25 and 0.75
of the slab-normal domain length. The root N=32 box has `(32,56,56)` cells,
N=64 has `(64,112,112)`, and N=128 has `(128,224,224)`; dimensions are
permuted for other primary axes. The uniform controls use the fine spacing
throughout. MeshBlock side length is eight root/fine cells for N=32 and 64;
the N=128 pilot uses 16.

The coefficient is constant `D=0.06245676208333333`, opacity is 4, and the
limiter is fixed at `λ=1/3`. The radiation-only equation is solved with gas
motion, thermal exchange, radiation force, and mixed-frame terms disabled.
There are twelve fixed steps of `Δt=0.00025` to `t=0.003`. The Fourier-mode
decay time `1/(D|k|²)=0.245341976`, so the final time is 1.223% of one decay
time. The reference is **analytic backward Euler** at each measured timestep,
not the continuous-time solution. For the cell-average comparison, the
Fourier amplitude is multiplied by `sinc(k_d Δx_d/2)` in every direction.

## Numerical and failure criteria

The source and binary SHA, generated input SHA, run command, Slurm script,
MPI logs, solver logs, history, field output, and face ledger are retained
with each run. `analyze_rotation.py` calculates volume-weighted absolute L1,
L2, Linf, regional errors, positivity, radiation-energy drift, shared-face
flux mismatch, actual solver counts and residuals. `compare_rotations.py`
constructs leaf-cell maps and compares complete final fields after the exact
coordinate permutation/reflection. A run enters the summary only when its
process return code is zero. The quality gate requires positive radiation
energy, initial cell-average error `<1e-12`, energy drift `<1e-12`, shared
flux mismatch normalized by `DA|k|` `<1e-11`, twelve converged Newton and
FGMRES solves with residuals `<1e-10`. The full N=32/64 matrix additionally
requires all 84 conditions at each resolution and a rotation-field mismatch
`<1e-12`.

The first N=64 uniform run at 16 MPI ranks failed at MPI initialization:
`MPI_Send_init` returned an invalid tag around 1.2–1.6 million. Athena++
encodes the local MeshBlock ID in the high tag bits (`lid << 11` in
`src/bvals/bvals_base.cpp`). The 16-rank uniform grid has too many local
MeshBlocks for this MPI implementation's tag ceiling. This is a resource
layout failure, not a numerical divergence. Uniform runs are retried with
32 ranks and the same physical input, source, binary, and MeshBlock size;
failed attempts remain preserved and are never used as measurements. Timing
at different rank counts is not compared as a performance result.

## Result locations

The full raw run tree is
`/home/kosuke/simulation/wor216_volume_runs_20261211/` and the XD original
is `/work/mizutaniks/wor216_volume_20261211/`. Analysis outputs, plots, and
the standalone HTML handoff are generated from scripts in this directory.
The earlier planar matrix remains in `../rotation_results_20261210/` and is
used only as a separate trend comparison; its wave vector magnitude differs.

## Results and adoption

The full N=32 and N=64 matrices completed with 84 unique numerical conditions
each. At N=64 there are 85 successful attempts because one 32-rank uniform
control was repeated; the final numerical summary keeps one result for that
condition. Twelve failed 16-rank uniform attempts are listed in
`results/excluded_attempts.csv` and remain on XD.

The first N=128 SMR-on pilot (XD job `362010`, block side 16) reached only
`t=0.0005`, or 2/12 fixed steps, before its one-hour limit. Both completed
steps converged. Slurm accounting reports **AllocCPUS=1** for that job,
although its MPI command requested 32 ranks; this was an allocation problem,
not evidence that twelve N=128 steps require six hours. The retry (XD job
`362246`) had **AllocCPUS=32** and completed all twelve steps to `t=0.003`
in `619.4 s`, with Slurm MaxRSS `131,238,972 K`. The two attempts used
identical input SHA-256
`3d432e60c6d1c9ac5e85add7a83caf607c0ef787d13d8f279749635c37226d13`
and binary SHA-256
`1a62404e8932666a50f38e4ba31354ef4e9f72682184999748c98626e860f698`.
Their elapsed times are therefore not a solver-performance comparison.
The incomplete attempt is retained in `results/excluded_attempts.csv`; its
partial logs and history are at
`/home/kosuke/simulation/wor216_volume_runs_20261211/n128_pilot_partial/`.
The completed retry's raw HDF, input, command metadata, and MPI/face logs
are at
`/home/kosuke/simulation/wor216_volume_runs_20261211/xd_archived_runs/m1_1_1_l1_1p75_1p75_s1_n128_smr_on_retry1/`.
Slurm accounting and the batch log are in `n128_representative/`.

The combined gate passed **168/168** unique completed conditions. Every run
had twelve converged Newton solves and twelve converged FGMRES solves; the
maximum Newton count per step was one. Across the matrix, the largest true
FGMRES relative residual recorded in the solver logs was `8.54e-11` against
the `1e-10` target. The largest final nonlinear L2 residual was `6.57e-16`.
The initial cell-average error was at most `4.44e-16`, the minimum radiation
energy was `0.9506138796`, and the maximum relative total-radiation-energy
drift was `4.35e-15`. The largest coarse/fine common-face mismatch normalized
by `DA|k|` was `2.45e-14`. There was no unexpected tangential fallback.

| Grid and slab normal | N=32 mean L1 | N=64 mean L1 | Observed p |
|---|---:|---:|---:|
| Uniform, finest spacing everywhere | 2.26215e-7 | 5.65934e-8 | 1.999 |
| SMR on, primary-wave-axis normal | 4.02420e-6 | 1.21501e-6 | 1.728 |
| SMR off, primary-wave-axis normal | 7.41001e-6 | 2.12870e-6 | 1.799 |
| SMR on, transverse-wave-axis normal | 1.15092e-6 | 3.30448e-7 | 1.800 |
| SMR off, transverse-wave-axis normal | 4.68598e-6 | 1.29672e-6 | 1.853 |

Here `on` and `off` refer only to the tangential coarse/fine reconstruction;
the common-face flux, center distance, diffusion coefficient, and solver are
the same. At N=64, turning it on reduces global L1 by a factor of `1.752`
for the 12 primary-normal configurations and `3.924` for the 24
transverse-normal configurations. All symmetry-related directions in each
role have equal L1 to within approximately `3.5e-18` across the full matrix.
After coordinate permutation/reflection, the maximum complete final-field
difference is `1.78e-15`; all SMR orbits are within `2.22e-16`. The uniformly
discretized control reaches the expected two-point second-order rate. The
SMR two-point rates are **1.73–1.85**, so this 3D extension does not by
itself establish asymptotic second-order convergence at a coarse/fine
interface. The N=128 representative below helps resolve the finer-grid
trend; it is not part of the full 12-direction matrix.

### Completed N=128 representative

The one completed higher-resolution case has mode `n=(1,1,1)`, lengths
`L=(1,1.75,1.75)`, x-normal fixed SMR, and tangential reconstruction on.
It passed the same per-run quality gate: twelve converged Newton and FGMRES
solves, minimum Er `0.9506094642`, relative total-Er drift `4.35e-16`,
common-face mismatch divided by `DA|k|` `3.14e-14`, maximum true FGMRES
relative residual `2.37e-11`, and maximum final nonlinear L2 residual
`2.93e-16`. Its L1 error is `3.17422354e-7`; for the same direction and slab
the N=32 and N=64 errors are `4.02419973e-6` and `1.21500565e-6`.
The two-point rate rises from `p=1.728` (32→64) to `p=1.936` (64→128).
At N=128, a band within `2/N` of each interface occupies `6.25%` of the
volume and accounts for `63.8%` of the global absolute L1 error, down from
`84.7%` at N=64. This supports the interpretation that the primary-normal
interface error becomes less dominant with refinement.

**Comparability limit:** the N=128 run uses cubic MeshBlocks with side 16,
whereas the N=32 and N=64 runs use side 8. The physical mode, cell width,
fixed timestep, solver settings, and analytic cell-average reference match,
but the MeshBlock layout does not. Only one N=128 orientation and the SMR-on
operator were run; there is no N=128 uniform/off control or rotated orbit.
The `p=1.936` value is a useful directional diagnostic, not proof of
asymptotic second-order convergence of the complete 3D matrix.

The error map shows a pronounced ridge at the two interfaces when their
normal is the primary wave axis. For the N=64 primary-normal SMR-on group,
the band within `2/N` of each face contains `12.5%` of the volume but
`84.7%` of the global absolute-L1 error. The same band's contribution is
`90.9%` with tangential reconstruction off. For transverse-normal slabs the
band contains `7.14%` of the volume and only `1.95%` (on) or `1.57%` (off)
of the global error; their reconstruction effect is distributed over the
domain. These bands shrink with N and are used for localization, not as a
separate global convergence-order claim.

The self-contained overview is `results/index.html`. Figures are
`results/volume_setup.pdf`, `volume_spatial_error.pdf`,
`volume_orientation_matrix.pdf`, `volume_spatial_convergence.pdf`,
`rotation_overlap.pdf`, `volume_vs_planar.pdf`, and the separate representative
`volume_representative_n128.pdf`. Their PNG counterparts,
full condition-level `summary.csv`, `regional_errors.csv`, `quality_gate.csv`,
`on_off_comparisons.csv`, `convergence_orders.csv`, `rotation_pairs.csv`,
`orbit_summary.csv`, and `excluded_attempts.csv` are in the same directory.
The representative's `summary.csv`, `regional_errors.csv`, `quality_gate.csv`,
Slurm record, and batch log are under `n128_representative/`.
The earlier planar result has a different `|k|` and decay time; its absolute
error is not a matched control for this 3D wave.

**Paper recommendation:** this result is suitable as supplementary evidence
that the fixed-SMR operator preserves total radiation energy and common-face
flux and respects coordinate permutation/reflection to roundoff for a smooth
3D Fourier mode. It also demonstrates that tangential reconstruction lowers
error at both slab-normal roles. Do not replace the existing Section 3.5
adoption figure or claim a measured second-order SMR rate in 3D until the
author has reviewed the sub-second-order two-point slopes and the completed
finer-grid representative, including its different MeshBlock side. No
production solver or manuscript file was changed.
