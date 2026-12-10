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

This section will record the full coverage, quality gates, role-wise spatial
orders, tangential reconstruction improvement, rotation mismatch, numerical
limitations, and paper recommendation once the queued matrix is complete.
