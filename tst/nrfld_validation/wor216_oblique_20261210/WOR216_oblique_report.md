# WOR-216 supplemental verification: oblique diffusion across fixed SMR interfaces

**Status:** verification completed on 2026-12-10; author decision on paper use pending.

## Test and reference

We extended the published Section 3.5 normal cosine test to three new Fourier
orientations: B, a gradient parallel to the x-normal coarse–fine interface;
C, a 45-degree x–y gradient; and D, a three-dimensional x–y–z gradient.
Case A repeats the normal x mode as a control. The fixed x slab is refined by
one level between x=0.25 and 0.75. The x and y domains are periodic [0,1];
Case D has z in [0,1], whereas A–C use a uniform, thin z direction with eight
root cells. All cells and MeshBlocks are cubic. Root N=32,64,128 and a
uniform grid with the same *finest cell width* are compared. All runs use the
same twelve steps of Δt=0.00025 through t=0.003, E₀=1, A=0.05, fixed
λ=1/3, constant opacity 4, radiation-only diffusion, and native
Newton–FGMRES+MG settings. Gas motion, radiation force, thermal exchange, and
mixed-frame terms are inactive.

The earlier WOR-216 normal-mode result was used to choose the geometry and
reference. We reran A on the common fixed timestep sequence because the older
run used a different measured sequence. At finest N=64/128/256, its older SMR
L1 errors were `7.08666e-7 / 1.79597e-7 / 4.51957e-8`; the new A values are
`7.14762e-7 / 1.80338e-7 / 4.52246e-8`. The small differences should not
be interpreted as changes in the spatial operator.

For k=2π times the orientation vector, the continuous reference is
`1 + A exp(-D |k|² t) cos(k·x)`. The **primary spatial reference** uses
the actual timestep sequence and the analytic backward-Euler amplitude
`Aₙ₊₁=Aₙ/(1+D|k|²Δtₙ)`. The initial and final reference are integrated
over each actual leaf cell. In particular, each active axis contributes
`sinc(k_d Δx_d/2)`. The code-unit diffusion coefficient inferred from the
existing test units is `D=0.06245676208333333`; no fit to the results is made.

The current SMR operator is run both with tangential reconstruction enabled
(its default) and with only that reconstruction disabled by the existing
runtime flag. Shared fine-face flux, center distance, diffusion coefficient,
and solver settings remain identical. Full-solve tangential retry is disabled
and logs are checked for retry or rejection. The production default and solver
algorithm are unchanged.
Source audit: `src/utils/nrfld_prototype_flags.hpp` defines the runtime
tangential flag; `src/utils/nrfld_face_reconstruction.hpp` builds the two
tangential offsets and positivity scale; `src/nr_multigrid/NRFLD.cpp` applies
the same optional offset in residual and Jacobian-vector paths. The new
verification-only `RunCommittedDiagnostic` prints the already-computed face
term without feeding a value back into either path.

## Numerical result

The full matrix, including L1/L2/Linf errors, regional errors, positivity,
energy drift, convergence iterations, and face diagnostics, is supplied in
`results/*.csv`. Figure C plots the volume-weighted absolute L1 error against
finest resolution. For B, C, and D the current tangential reconstruction
reduces the SMR error substantially. Case A is unchanged by the switch, as
expected because its exact field has no tangential gradient.

| Case | Finest N | Uniform L1 | SMR on L1 | SMR off L1 | on/off error ratio |
|---|---:|---:|---:|---:|---:|
| A | 256 | 1.173e-8 | 4.522e-8 | 4.522e-8 | 1.00 |
| B | 256 | 1.173e-8 | 2.931e-8 | 6.494e-7 | 0.0451 |
| C | 256 | 2.326e-8 | 3.370e-7 | 7.224e-7 | 0.467 |
| D | 256 | 3.462e-8 | 3.615e-7 | 9.330e-7 | 0.387 |

The observed L1 orders between finest N=128 and 256 are as follows:

| Case | Uniform | SMR on | SMR off |
|---|---:|---:|---:|
| A | 2.000 | 1.996 | 1.996 |
| B | 2.000 | 2.000 | 1.685 |
| C | 1.999 | 1.940 | 1.930 |
| D | 2.000 | 1.950 | 1.776 |

Thus the current SMR operator maintains approximately second-order global
L1 convergence for the oblique C and D modes over the measured range, with
slightly lower observed exponents than the uniform controls. We do not infer
asymptotic order beyond these three resolutions.

For Case B, the analytic x-normal flux is zero. Figure D uses the **actual
committed discrete subface flux from the final step (cycle 11), and normalizes
it by `D A |k|`, avoiding
a zero denominator. The area-weighted mean absolute normalized flux for SMR
on is `5.54e-5, 1.72e-5, 4.51e-6` at finest N=64,128,256. Without
reconstruction it is `0.1859, 0.1850, 0.1851`, including strong alternating
positive and negative subface fluxes that cancel in a signed net sum. The
reconstruction therefore removes the leading spurious normal coupling in this
test. For B, the global L1 order of the SMR-on solution is almost exactly two;
SMR-off converges more slowly (about 1.7–1.8 between successive resolutions).

For Case C at finest N=256, SMR-on has 2.14 times smaller global L1 error
than SMR-off, but remains 14.5 times above the uniform-grid error. The error
maps and regional CSV show that the interface band contributes roughly 60%
of the global L1 error with reconstruction and 79% without it, although the
band occupies only 6.25% of the domain at root N=128. This shows that the
interface remains the dominant accuracy limitation for an oblique mode; the
reconstruction improves it without making SMR equivalent to a uniform fine
grid.

For three-dimensional D at finest N=256, SMR-on is 2.58 times more accurate
than SMR-off in global L1, while still 10.4 times above the uniform control.
The interface band contributes 56% of global L1 with reconstruction and 79%
without it. Both tangential directions therefore matter, but the fixed
interface remains a visible source of error.

The exact initial cell average agrees with all HDF initial fields to the
reported double-precision output (`max initial error=0`). The maximum
relative total radiation-energy drift over accepted runs is `3.33e-15`;
all reported final radiation energies stay positive. Every accepted run has
12/12 converged Newton and FGMRES solves, one Newton iteration per step,
maximum nonlinear L2 residual `3.49e-15`, and maximum reported FGMRES
relative residual below `9.97e-11` (requested threshold `1e-10`). There is
no hidden tangential retry. Integrated coarse and fine x-face contributions
cancel to better than `1.21e-13` when normalized by a physical
`Δt × patch area × D A |k|` scale.
At finest N=256, the total FGMRES iterations over twelve steps were A:
`36 / 84 / 72`, B: `36 / 96 / 84`, C: `36 / 96 / 84`, and D:
`48 / 96 / 84` for uniform / SMR on / SMR off, respectively. These are
iteration counts, not wall-time ratios.
For Case B, a relative quotient of the two nearly-zero signed face fluxes
is ill-conditioned and is deliberately not used as a conservation metric.

## Three-dimensional run and infrastructure note

The N=32 and N=64 Case D runs with 8³ MeshBlocks showed the same qualitative
improvement as Case C: at finest N=128, L1 is `1.397e-6` with reconstruction
and `3.195e-6` without, versus `1.384e-7` on uniform. A control at N=64
with 16³ MeshBlocks reproduced these L1 values within `1.1e-20` absolute.
At N=128, the
original 8³ MeshBlock decomposition exceeded XD's MPI tag upper bound during
MeshBlock initialization, before any physical step. Those failed runs are
preserved and excluded. The N=128 runs use 16³ cubic MeshBlocks, retaining
the same cells, domain, operator, timestep and tolerance. This is a resource
workaround, not a solver change.

## Figures and provenance

- Figure A: initial cell-averaged fields, slab, MeshBlock pattern, and k direction;
  companion x–y/x–z slices for D.
- Figure B: final Er and signed error against analytic BE cell averages on a
  common color scale; interface zooms show small errors hidden by that scale.
- Figure C: global L1 spatial convergence for all orientations and grid types.
- Figure D: signed B-case normal flux at individual fine subfaces and its
  area-weighted mean absolute value versus resolution.

**Draft captions (explanatory figures).** Figure A: Initial cell-averaged
radiation energy of the periodic cosine modes. Dashed lines mark the two
fixed x-normal coarse–fine interfaces, the shaded region is refined, thin
lines mark MeshBlock boundaries, and arrows indicate wavevector direction.
Figure B: Final `E_r` at t=0.003 and signed error relative to each leaf
cell's analytic backward-Euler average. Rows are uniform, SMR with, and SMR
without tangential reconstruction; each case uses a common signed-error
color scale. The supplemental zoom uses a tighter common scale and clips the
largest without-reconstruction errors. Figure C: Global volume-weighted
absolute L1 error versus finest resolution. The gray line indicates second
order; its vertical placement is a visual guide only. Figure D: Actual
committed x-normal flux on fine subfaces of the left interface for the
purely tangential B mode, normalized by `D A |k|`. The right panel is the
area-weighted mean absolute subface flux over both interfaces and all z.

The scripts, figures, numerical CSV, actual input files, and source/binary
hashes are archived beside this report; `README.md` gives regeneration
commands and raw-data locations. The fixed publication source is
`54494e9ee31c8abf87e2a7b9429748516383dd5d` (src tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`). The isolated verification
source commit is `2edabf29575d1d4a190538e7fe8aa62ff7d6d163` (src tree
`238992be59402a7bff741f782707352baacd8264`). The local double-precision
MPI binary SHA-256 is
`5488f4858fe27c696372c49d0daa553fa1d10dac0597d71655cf957d28c254c5`;
the XD O3 double-precision MPI binary SHA-256 is
`180024b5bf49d298d466cb8bc09d6636262c3cad6b77194ef5ac3eb81ce917f3`.
The exact binary/input SHA of each run is recorded in its `command.json` and
`results/summary.csv`.

The N=32 A–C matrix was run locally on one MPI rank using Ubuntu GCC 15.2
`mpicxx`, `-O3 -std=c++11`, double precision, MPI, and double HDF output.
The N=64/128 A–C runs and all D runs used XD2000, GCC 8.5 with oneAPI MPI,
the same `-O3` double/MPI/HDF options, and 16 MPI ranks, except the D N=128
matrix which used 32 ranks and 16³ blocks. XD Slurm execution records,
including partitions, assigned nodes, elapsed times, and failed initial
8³ attempts, are in `results/slurm_jobs.psv` and `results/slurm_logs/`.
These are verification results, not hardware performance comparisons.

**Paper use:** Case B and C are a convincing supplemental verification of the
role of tangential reconstruction, and D tests both tangential directions.
The original Section 3.5 figure and wording should stay unchanged until the
author chooses whether to include these results as an additional figure or a
short text statement. No production solver or TeX edit was made.
