# WOR-216 Feng et al. (2018): independent comparison, stage 1

2026-12-11. This is an **isolated experimental branch**. The fixed
publication source (`54494e9ee31c8abf87e2a7b9429748516383dd5d`,
`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`) is unchanged.
The branch starts from isolated prior verification commit `462676f92`;
that branch's `src` tree is `233a29b4e8f5bba537aec4f206d24e0dbea2bc3b`.
No new production solver option or default has been installed in this stage.

## Paper and code correspondence

The paper's **printed Figure 4 was rendered and read**, not reconstructed
from extracted text. It labels QIF Λ and LIF Δ as the stencils used in the
paper; QIF Π and LIF little-Π are alternatives. The paper's Helmholtz
equation `βu - div(M grad u)=f` matches constant-coefficient backward Euler
diffusion with `β=1`, `M=dt D`, and `f=E_old` when there are no other terms.
For a variable coefficient or coupled FLD Schur system, this correspondence
does not make the full nonlinear operators identical.

The fixed publication NR-FLD source in
`src/utils/nrfld_face_reconstruction.hpp` forms a fine-sibling tangential
offset and applies a positivity scale. `src/nr_multigrid/NRFLD.cpp`
exchanges `D` and `D(E-offset)` moments, restricts the fine subface moments,
and uses the same integrated coarse/fine face flux in the composite
residual. The exact 1D two-point face gradient is Feng LIF Eq. (3.19):
`G=2C/3+F/3`, `(F-G)/h=(F-C)/(3h/2)`. For a flat 2D interface, constant
coefficient and inactive positivity scale, its fine-sibling tangent term is
algebraically Feng LIF Δ Eq. (4.13):
`G=2C/3+2F_upper/3-F_lower/3`. This equivalence was checked symbolically.
In 3D the current additive extension reproduces affine functions but not
the mixed tangential `yz` monomial exactly. None of these identities implies
the global NR-FLD residual, nonlinear limiter, or MG operator is the same
as Feng's FAS operator.

The fixed self-gravity MG in `src/gravity/mg_gravity.cpp` interpolates a
coarse tangential plane with centered slopes and combines it with one fine
value using `1/3(2C_t+F)`. Its local interior face is geometrically like
the LIF little-Π alternative, though the complete gravity algorithm has
its own corner rules and flux balancing. The FLD Schur MG in
`src/linear_solver/linearMG/linearMG.cpp` contains a similar octet boundary
routine. These are **MG boundary operations**, separate from the NR-FLD
physical face flux, from restriction/prolongation, and from Feng's FAS
coarse-level force correction. Feng's mass correction must not be applied
again to a flux already shared between fine and coarse cells.

For an outward-normal flux on one coarse face of area `A_C` tiled by fine
subfaces `s`, the conservative condition is
`A_C F_C = sum_s A_s F_s`. If a Feng-style coarse zombie `Z_C` is used
only to represent this flux through a coarse-grid difference
`F_C = -M_C (Z_C-C)/H`, its required value is
`Z_C = C - H sum_s(A_s F_s)/(A_C M_C)` (for `M_C>0`). Each `F_s`
uses its own subface coefficient `M_s` and fine ghost; replacing them by
an unweighted mean is wrong for variable coefficients. In our composite
flux form the sum is inserted directly into the coarse residual, so no
additional zombie or FAS mass correction is added. Feng's modified
coarse force corrects a *different* FAS coarse equation.

## Independent stencil checks

`stencil_moments.py` uses exact rational arithmetic and writes
`results/stencil_moments.csv`. QIF Λ/Π reproduce all 2D monomials through
degree two at the point-value ghost; LIF Δ/little-Π reproduce constants
and affine functions. All four methods contain negative weights in at
least some situations, so unbounded use on a positive sharp front can
create undershoots. This is a local check, not a full positivity proof.

**Printed CI formula warning:** In the supplied PDF, Eq. (3.24) prints
`(-1/9,10/21,2/3,-2/63)` and Eq. (3.25) prints a right-side coefficient
`21/10`. At the actual 1D ghost coordinate, Eq. (3.24) fails the linear
moment; Eq. (3.25) fails even the constant moment. These are the literal
rendered formulas. The independently derived cubic Lagrange ghost weights
are `(16/35,1,-3/5,1/7)`. We keep the printed audit and the geometric
alternative separate; neither is silently labeled a reproduction of the
paper's CI implementation.

## 1D paper reproduction

`feng_1d_helmholtz.py` assembles the cell-center point-value composite
Helmholtz matrix independently, with `(0,2)`, zero Neumann boundaries,
`M=β=1`, exact `cos[π sin(πx/2)]`, and refined `[0.5,1.5]`. N runs from
8 to 512. LIF and QIF maximum errors match the paper's Table 1 to its
printed rounding (largest relative difference under `4.5e-4`); for N=512
we obtain LIF `2.72374176e-5` and QIF `3.46853878e-5`. The shared flux
conserves mass to roundoff. The geometric cubic CI alternative is
nonconservative and does not reproduce Table 1's CI values; at N=512 it
gives `3.68977272e-5` versus the table's `3.751e-5`.

## 2D flat-interface comparison

`feng_2d_slab_helmholtz.py` assembles the **same periodic composite
linear system** for five candidate ghost formulas, with each physical
fine subface flux inserted into both adjacent cells with opposite signs.
The domain is `[0,1]×[0,1.75]`; the x-slab `[0.25,0.75]` is refined
once. The manufactured solution is `1+0.05 cos[2π(x+y/1.75)]`,
`β=D=1`. Both point-value and exact cell-average source/reference
formulations are reported, with uniform controls at the coarse and fine
cell widths. This is an interface-only comparison, **not** Feng's
box-in-box Tables 2–3 reproduction. No corner exception is exercised.

At root N=64, the cell-average absolute L1 results are:

| Method | L1 |
|---|---:|
| Uniform N=64 | 2.092490e-5 |
| LIF Δ / current 2D | 1.714236e-5 |
| LIF little-Π | 1.544649e-5 |
| QIF Λ | 1.386999e-5 |
| QIF Π | 1.350297e-5 |
| Cell-average-adapted QIF Π trial | 1.336155e-5 |
| Uniform N=128 | 5.231881e-6 |

All five composite methods show near-second-order L1 convergence over
N=16,32,64 and conserve the manufactured equation's integral to about
`1e-12` or better at N=64. At point values, LIF Δ is actually the most
accurate of these five on this mode. Therefore, neither higher stencil
degree nor a lower local ghost error guarantees a lower global error.
These are **independent solver** values, not Athena++ measurements.
At N=64 the composite system has 17,920 unknowns; assembled nonzeros are
89,824 for LIF Δ, 90,720 for little-Π, and 91,168 for each QIF trial.
This small footprint difference does not establish MPI or MG runtime
cost. The direct SciPy solve times in the CSV are diagnostic only.
For this **specific direct-common-flux composite assembly** at N=64,
LIF Δ has no positive off-diagonal entries and is volume-weighted
symmetric to roundoff. The other four candidates have some positive
off-diagonal entries and nonzero weighted asymmetry; see the CSV's
`positive_offdiagonal_max` and `volume_weighted_asymmetry_max`.
This is a structural caution, not evidence of an unstable eigenmode.
It also does not contradict Feng's results, because their complete
zombie/FAS construction and corner rules are not assembled here.

The separate `QI_Lambda_nonconservative` control retains QIF Λ for the
fine ghost but takes the coarse face difference to a bilinearly
interpolated covered coarse-center value, without matching the two
physical fluxes. On the cell-average mode, N=16/32/64 global L1 is
`2.15409e-4 / 6.92852e-5 / 3.30042e-5`; the last refinement has
order 1.07, versus about 2 for conservative QIF Λ. The mean absolute
**local** coarse/fine face-flux difference is
`1.11357e-2 / 5.59924e-3 / 2.80364e-3`, roughly first order.
The signed global mass defect happens to be ≤`1.3e-12` here because
the symmetric Fourier mode cancels positive and negative interface
defects. That signed value alone would falsely suggest local flux
conservation. The result illustrates why global L1, signed mass,
and subface absolute flux mismatch must be reported separately.
This is our nonconservative control on a slab, not a reproduction of
Feng's QI result on its box-in-box grid.

## 3D local face-flux oracle and reused Athena++ result

`feng_3d_face_oracle.py` uses the existing WOR-216 three-component mode,
the exact face-averaged Fourier flux, and a common coarse/fine plane.
The 3D stencil extensions are explicitly *our* constructions, not
formulae given by Feng Section 7. At root N=64 using exact cell averages,
mean absolute local subface flux errors are: additive LIF Δ
`2.575954e-4`, tensor little-Π `2.019652e-4`, literal point-value QIF Π
`6.756250e-5`, literal QIF Λ `7.264614e-5`, and cell-average-adapted
QIF Π `9.908419e-6`. The last value reproduces the previous integrated
prototype's analytic local oracle. Literal point-value formulas should
not be assumed appropriate for cell averages.

The derived cell-average QIF Π ghost has normal weights
`G=(1/2)C_t+(3/4)F0-(1/4)F1`, where `C_t` is the coarse cell average
interpolated to the fine subface using centered y/z slopes and a mixed
yz difference. The exact-rational moment audit proves that this ghost
reproduces **every total-degree ≤2 polynomial's fine-cell average** in
three dimensions, including the yz term. Its centered fine-cell
difference therefore gives the exact face-normal gradient for such a
quadratic. This is a local property; it does not prove global accuracy
or stability for variable-coefficient FLD.
The same exact-rational audit gives a negative ghost value
`-2411/6400` when each positive-weight input is 0.01 and each
negative-weight input is 1. This deliberately discontinuous positive
pattern shows why a nonlinear positivity strategy needs separate tests;
it is not a result from a smooth Fourier calculation.

The **previously completed**, isolated Athena++ integrated prototype
already applied a cell-average-adapted quadratic normal flux plus coarse
tangent reconstruction to one smooth 3D fixed-SMR mode. See
`../wor216_oblique_20261210/integrated_interface_20261211/REPORT.md`.
At base N=64, its SMR global L1 was `1.74452659e-7`, versus
`1.21500565e-6` for the current SMR method, `2.26214936e-7` for
uniform width `1/64`, and `5.65934086e-8` for uniform width `1/128`.
It preserved total radiation to about `3e-16`, kept Er positive, and
converged the nonlinear and linear solves. This one mode is encouraging;
it is not a production-qualification result and must not be conflated
with Feng's literal QIF Π.

## Matched-bin Athena++ 3D tangent trial

To isolate tangent interpolation from the normal gradient, we used the
**same XD binary** and input for current, a 3D cell-average little-Π-like
coarse tangent plane with the old two-point normal gradient, and the
previous cell-average Π-like quadratic-normal prototype. The new
current/little-Π runs are Slurm 362565–362567; the N=32 quadratic run
is 362569. The N=64 quadratic run 362394 was already complete and is
reused. All six rows in `results/athena_littlepi_matched.csv` have the
same source tree `233a29b4e8f5bba537aec4f206d24e0dbea2bc3b`, the
same XD binary SHA `ef3ca8b6...`, and, within each N, the same input
SHA. The local raw HDF and all rank logs are at
`/home/kosuke/simulation/wor216_feng_runs_20261211/` for the new runs,
and `/home/kosuke/simulation/wor216_exact_jv_runs_20261211/n64_full`
for the reused quadratic run. Rank-0 logs, inputs, manifests, scripts,
and sacct records are archived in `results/provenance/`.

| Root N | Current L1 | Little-Π-like tangent L1 | Cell-average Π-like quadratic L1 |
|---:|---:|---:|---:|
| 32 | 4.02419973e-6 | 4.01256433e-6 | 7.07539622e-7 |
| 64 | 1.21500565e-6 | 1.21335888e-6 | 1.74452659e-7 |

Changing only the coarse tangent plane lowers global L1 by 0.29% at
N=32 and 0.14% at N=64. It lowers the local L∞ peak more substantially
(N=64: `3.90125e-5` to `2.41262e-5`). The cell-average quadratic
normal+tangent trial lowers N=64 L1 by a factor 6.96 and L∞ by a factor
22.3 relative to current. Its N=32→64 L1 order is 2.02 versus 1.73
for current. These two N points are not a broad convergence proof.

All six runs have positive Er (minimum ≥0.950615 at N=64), all 12
backward-Euler steps converged, maximum relative integrated Er drift
≤2.90e-16, and maximum normalized coarse/fine face mismatch
≤2.56e-14. Maximum FGMRES true relative residual is below 3.00e-11.
The quadratic trial requires more solver work: at N=64 it used 216
FGMRES iterations and maximum 3 Newton iterations per step, compared
with 84/1 for current and 72/1 for the tangent-only trial. XD jobs
shared a node and include read-only face diagnostics; wall seconds are
recorded for provenance **but are not a matched performance benchmark**.
The one-step global finite-difference Jacobian check for the tangent-
only trial (Slurm 362568) gives a coarse/fine-region relative L2 Jv
mismatch `8.50e-13` for a smooth direction at epsilon `1e-4`, and
`1.01e-12` for the first Newton direction. This is at the numerical
roundoff level for that check. The `results/provenance/littlepi_jv_mpi0.log`
contains all epsilons and regions.

The initial Slurm 362564 setup failed before simulation because XD's
site oneAPI initializer reported a missing optional `vtune` module
under `set -e`. The script now tolerates that initializer return value
and verifies `mpirun`; the subsequent jobs all completed. The failed
setup is excluded from numerical comparisons and retained in sacct/logs.

## Variable coefficient control

`variable_coefficient_1d.py` tests smooth 10×/100× diffusivity and an
intentionally under-resolved narrow diffusivity peak at the interface.
The smooth cases retain near-second-order error convergence for LIF/QIF.
For the narrow peak, QIF's stiffness matrix acquires positive
off-diagonal entries at N=32/64, while LIF's does not. This illustrates
the paper's Eq. (3.28) diagonal-dominance condition. The narrow peak is
unresolved at those N and its manufactured-solution error is very large;
the experiment is a structural robustness diagnostic, not an accuracy
recommendation for the unresolved physical problem.

An additional **point-value** 2D manufactured test uses smooth periodic
`D(x)=exp[ln(c) sin²(2πx)]`, `c=10` and `100`, with the same oblique
solution and domain as the constant-D slab. Each coarse/fine subface
uses the same physical `D_face` on both sides. The source contains the
analytic `D'(x) ∂_x u` term; the variable-D *cell-average* source was
not derived and is intentionally not run. At root N=64, for c=10,
LIF Δ/QIF Λ/QIF Π L1 values are
`1.07058e-4 / 1.20425e-4 / 1.20447e-4`; uniform with the same coarse
width is `2.00346e-5`. For c=100 they are
`2.94307e-4 / 3.14863e-4 / 3.14894e-4`, versus coarse uniform
`7.03644e-5`. Across N=16,32,64, all conservative methods remain
roughly second order, and all solutions remain positive on this smooth
test. The higher-order ghost formulas do **not** improve global error
here; LIF Δ is the lowest-error composite candidate. These numbers
measure a particular high-contrast coefficient profile and a point-
value Helmholtz operator. They cannot yet rank nonlinear FLD choices.

## Literal Feng QIF Π trial in isolated Athena++

An additional isolated source commit `d960ce6550e981fdf1aea7512e826f651629f25e`
(`src` tree `834616489c284e402813ed33012ff424230932c1`) adds an
environment-gated **literal point-value QIF Π** ghost interpolation
(`ATHENA_WOR216_FENG_QIF_PI=1`). This is deliberately applied to the
cell-average Er for comparison; it differs from the independently
derived cell-average Π-like quadratic trial above. The coarse face uses
the same area-integrated fine flux through the D-weighted moments. In
one dimension, the ghost is `8/15 C + 2/3 F0 − 1/5 F1`. The experimental
three-dimensional tangential plane uses a tensor quadratic interpolation
from the surrounding 3×3 coarse cells; this is **our extension**, not
an equation printed in Feng et al. The source passes an optimized local
MPI build. It is not merged into the publication solver or selected by
default.

XD Slurm jobs 362576 (N32 QIF Π), 362577 (N32 finite-difference Jv),
362578 (N64 QIF Π), and 362579 (same-binary N32/N64 current controls)
all completed with exit code zero. The binary SHA-256 is
`ea37ed52dfbfed1c4a6905a66c46b6216ed4f9490b18def1822c33188a84e27c`.
The input SHA-256 is matched within each N; the source and binary are
identical for each trial/control pair. Raw HDF, all-rank logs, batch logs,
commands, input, and manifests are in
`/home/kosuke/simulation/wor216_feng_runs_20261211/n{32,64}_{current_control,literal_pi}`
and the separate `n32_literal_pi_jv` directory. The Slurm scripts are
`xd_*literal_pi*.sbatch`; tabulated results are in
`results/athena_literal_pi_matched.csv` and
`results/athena_literal_pi_regions.csv`.

| Root N | Current L1 | Literal QIF Π L1 | Current / QIF Π | Current FGMRES | QIF Π FGMRES |
|---:|---:|---:|---:|---:|---:|
| 32 | 4.024199733e-6 | 1.814664303e-6 | 2.218 | 60 | 96 |
| 64 | 1.215005651e-6 | 5.615690990e-7 | 2.164 | 84 | 216 |

The N32→64 L1 order is about 1.69 for literal QIF Π and 1.73 for the
current method; the two-point trend is **not** a general convergence
proof. At N64 the cell-average-adapted quadratic prototype above has
L1 `1.74453e-7`, substantially lower than literal point-value QIF Π,
with 216 total FGMRES iterations in its separate matched set. Across
the literal QIF Π runs Er stays positive (minimum ≥0.950615), total
Er drift is ≤1.46e-16, and the maximum normalized coarse/fine face
flux mismatch is ≤4.55e-14. Maximum true FGMRES relative residual is
<1.9e-11; maximum Newton iterations is three. The N32 global
finite-difference Jv diagnostic gives coarse/fine-region relative L2
error 8.50e-13 (smooth direction, epsilon 1e-4) and 8.59e-13
(Newton direction). Therefore the implemented residual and linear action
agree in this test. The jobs ran on shared nodes with diagnostic output;
their elapsed seconds are preserved but are not a performance comparison.

The literal QIF Λ diagonal stencil reaches two transverse fine cells
beyond some MeshBlock faces. On the **slab configuration tested here**,
those neighbours are same-level fine blocks and the XD NGHOST=2 exchange
provides the needed values. A general corner/edge AMR configuration
may have a coarse transverse neighbour; this extension has **not**
been validated there. It is an isolated runtime trial, not a safe
general production switch.

### Four-method same-binary Athena++ comparison

Source commit `611e5c2dc161bef8daf4ef5bc0ff79076cf76d79`, `src`
tree `0b7f5c7e76deb0e654b5a7e11d7eac45d7a149c7`, and optimized XD
binary SHA-256 `35e901d0c878be54b4ece4715ccbbbbbbe2bc669a568b5240242647825410ff3`.
This isolated source adds QIF Λ as a second opt-in trial and retains
the current/LIF little-Π/QIF Π modes. The 3D Λ formula is our tensor-
diagonal extension of the *two-dimensional* original stencil. All
methods have exactly the same input SHA within N, same 32-rank/node
placement, 8³ MeshBlocks, 12×2.5e-4 steps, t=0.003, analytic BE
cell-average reference, and ordinary 1e-10 Newton/FGMRES thresholds.

| Root N | Method | Global L1 | FGMRES total / 12 steps |
|---:|---|---:|---:|
| 32 | Current / LIF Δ-like | 4.024199733e-6 | 60 |
| 32 | LIF little-Π tangent trial | 4.012564330e-6 | 48 |
| 32 | QIF Π point trial | 1.814664303e-6 | 96 |
| 32 | QIF Λ diagonal point trial | 1.960612310e-6 | 120 |
| 64 | Current / LIF Δ-like | 1.215005651e-6 | 84 |
| 64 | LIF little-Π tangent trial | 1.213358878e-6 | 72 |
| 64 | QIF Π point trial | 5.615690990e-7 | 216 |
| 64 | QIF Λ diagonal point trial | 5.742942339e-7 | 216 |

The N32→64 two-point L1 orders are 1.728, 1.726, 1.692 and 1.771,
respectively. QIF Π/Λ have about 2.16×/2.12× lower L1 than current
at N64, but both use 216 FGMRES iterations versus 84 for current.
The previously tested **cell-average-adapted** normal+tangent
quadratic method is a different scheme and has L1 `1.74453e-7` at N64;
its source/binary lineage differs from this four-method table.

All eight same-binary runs have minimum Er >0.9506, maximum total Er
drift ≤2.91e-16, normalized shared-face flux mismatch ≤5.29e-14,
maximum true FGMRES residual ≤4.34e-11, and at most three Newton
iterations per step. Slurm 362580 (N32 Λ at 16/32 ranks and N32
current), 362581 (Λ finite-difference Jv), 362582 (N64 Λ), 362583
(N32/N64 Π), 362584 (N64 current), 362585 (N32 rotation/reflection),
and 362586 (N32/N64 little-Π) all completed. The N32 Λ Jv mismatch
in the coarse/fine-face region at epsilon 1e-4 is 8.52e-13 for the
smooth direction and 9.68e-13 for the first Newton direction.

N32 Λ final HDF arrays are **bitwise identical** between 16 and 32
MPI ranks. After remapping the full Er field of 451,584 cells to the
same coordinates, x↔y, x↔z and y-reflection controls each have maximum
absolute difference `2.220446049250313e-16` from the original.
That is double-precision machine epsilon for this problem, supporting
coordinate symmetry on the tested slab. It does not establish the
corner/edge behavior. The raw all-rank logs and HDFs are stored under
`/home/kosuke/simulation/wor216_feng_runs_20261211/`; small manifests,
input, scripts and rank-0 logs are versioned in `results/provenance/`.
`analyze_athena_lambda.py` and `analyze_lambda_symmetry.py` regenerate
the matched and symmetry CSV files. The shared/test queues and
diagnostic I/O make elapsed seconds unsuitable for comparing runtime;
the FGMRES counts are direct solver-work evidence, not a timed cost
ratio.

The reviewed pre-pilot `79954049a` snapshot is archived in Dropbox at
`AstroResearch/FLD_Paper_WOR213_Review_20261209/raw_packages/wor216_feng_20261211_79954049a/`.
Its `study/` directory contains the scripts, CSVs, figures, HTML,
report, and small provenance (197 files, size-checked against the local
snapshot). The `raw/wor216_feng_raw_20261211_79954049a.tar.gz` archive
contains the matched Athena HDFs/all-rank logs, Lambda MPI and symmetry
controls, and the Jv log. It is 63 MB compressed, SHA-256
`257686b353cd155f23108e63b59b449155d03a4134943e6fdb1ba3f411d3ee2c`;
the Dropbox copy was size-checked. Per-HDF SHA-256 hashes are in
`results/provenance/lambda_hdf_manifest.csv`.

The updated study including Slurm 362590/362591 variable-limiter pilots
is at `AstroResearch/FLD_Paper_WOR213_Review_20261209/raw_packages/wor216_feng_20261211_464c82fc1/`.
Its `study/` directory contains this report, the updated self-contained
HTML and all small provenance. Its `raw/wor216_feng_varlimiter_raw_20261211_435c96348.tar.gz`
contains both pilots' HDFs and all-rank logs (SHA-256
`5bb002851b046a6a42e8800f96559914c20860e2aba7e40357fd6dede3075c9f`).
The older raw archive above holds the matched constant-limiter runs.
The high-R uniform N32/N64/N128 raw HDFs and all-rank logs are in the
same Dropbox folder under `raw/wor216_feng_highR_uniform_raw_20261211_c5a512aa7.tar.gz`
(SHA-256 `227297f625e204899de198ac4d00fc5a5c136cbe5b3400935e84c8677a8db694`).
The smooth 10× variable-coefficient pilot, main SMR, uniform controls,
and excluded local pre-step failure are archived there as
`raw/wor216_feng_varcoeff10_raw_20261211.tar.gz` (SHA-256
`431e9e48f084bccb864c41d739390bfee999224c0d83010055bf19b2d0373d8e`).
The analogous smooth 100× series is archived as
`raw/wor216_feng_varcoeff100_raw_20261211.tar.gz` (SHA-256
`c17604f63e8bdd27cac820c99808b3343af3667521e29682cd261f864fe1ae2e`).

`plot_2d_error_maps.py` also saves the N64 signed 2D cell-average error
map and region-wise L1 contributions. The coarse and fine regions each
occupy half the domain by volume. For LIF Δ the interface band within
`2/N` of either interface occupies 12.5% of the domain and contributes
`2.82127e-6` of the global `1.71424e-5` L1; the remaining 87.5%
contributes `1.43211e-5`. For cell-average-adapted QIF Π the band
contributes `1.68598e-6` of global `1.33616e-5`. Thus this smooth
2D problem's error is spatially distributed; a large local interface
error is not by itself the whole-domain L1. The individual per-cell CSV
files (12 MB total) remain in the local results folder and are
regenerated by the script; the compact regional CSV and Figure are
versioned here.

## Variable-flux-limiter pilots (isolated source)

Two additional N32, 32-rank, 12-step 3D slab pilots exercised all four
methods with `fixed_flux_limiter=false` in the same binary. Both use
`Er=1+0.5 cos[2π(x+y/1.75+z/1.75)]`, radiation-only evolution, and
the same mesh and solver thresholds as the matched constant-limiter
comparison. Slurm 362590 retained `const_opacity=4`, `dt=2.5e-4`,
`t=0.003`. The cell-centered interior estimate of
`R=|grad Er|/(sigma_R Er)` had maximum only `2.87e-4`, so it is
effectively still in the diffusion limit. Slurm 362591 used
`const_opacity=4e-4`, `dt=2.5e-8`, `t=3e-7`: opacity and time were
each reduced by 10,000, keeping their product and the approximate
diffusion evolution scale comparable while raising estimated R.
For the latter the cell-centered estimate has median `1.87` and
maximum `2.90`; the corresponding *estimated* Levermore-Pomraning
limiter is approximately `0.256` and `0.212`, versus `1/3` in the
diffusion limit. These are interior cell-gradient estimates, **not**
the actual lagged face coefficients used by the solver.

| Pilot | Method | Total Newton | Total FGMRES | Min Er | Max relative Er drift | L1 difference from current |
|---|---|---:|---:|---:|---:|---:|
| R≪1 | Current | 12 | 60 | 0.5064 | 1.02e-15 | 0 |
| R≪1 | Little-Π | 12 | 48 | 0.5064 | 1.02e-15 | 7.09e-6 |
| R≪1 | QIF Π | 27 | 108 | 0.5064 | 1.16e-15 | 2.33e-5 |
| R≪1 | QIF Λ | 28 | 140 | 0.5064 | 1.02e-15 | 2.33e-5 |
| R≈1–3 | Current | 12 | 64 | 0.5060 | 1.16e-15 | 0 |
| R≈1–3 | Little-Π | 24 | 109 | 0.5060 | 7.25e-16 | 6.14e-6 |
| R≈1–3 | QIF Π | 36 | 174 | 0.5060 | 1.31e-15 | 1.86e-5 |
| R≈1–3 | QIF Λ | 30 | 168 | 0.5060 | 3.91e-13 | 1.85e-5 |

All 8 cases completed 12 steps and converged Newton and FGMRES.
The saved initial/final Er fields were positive; intermediate minimum
Er was not output. The maximum logged true linear relative residual
for the high-R cases was `9.71e-11`, below the `1e-10` threshold.
The L1 numbers in the last column are **method-to-method differences,
not accuracy errors**: nonlinear FLD has no analytic BE Fourier-mode
solution here. A fine uniform or independently converged reference
is still needed before ranking nonlinear accuracy. Slurm nodes were
shared and each method ran sequentially with diagnostic I/O; the
elapsed seconds are not a production performance comparison. The
analysis script `analyze_variable_limiter_pilot.py` regenerates the
two CSVs; inputs, rank-0 logs, HDF SHA manifest, binary SHA, and
Slurm records are in `results/provenance/variable_limiter/`. Full
HDFs and all-rank logs are retained under the local raw-run directory.

### High-R numerical uniform references

To resolve the accuracy ambiguity above, Slurm 362612 ran uniform N64
and N128 controls with the same source/binary, physical state, opacity,
fixed timestep sequence and final time. Slurm 362620 ran uniform N32;
the identical job was first submitted to the busy M-debug queue as
362616, canceled before start, then moved to M-test-a. All three
uniform runs finished 12/12 steps, with saved final Er minimum ≥0.5057,
total Er drift ≤1.89e-15, and logged true FGMRES relative residual
≤1.73e-12. No failed or incomplete run was included.

`analyze_highR_reference.py` builds each full uniform numerical field,
averages the N128 and N64 fields **conservatively over each target cell**,
and compares every SMR cell on its own volume. The N64/N128 Richardson
estimate assumes leading O(h²) uniform-grid spatial error and is a
second, explicitly approximate reference. Neither is an analytic
nonlinear FLD solution. At t=0, the maximum cell-average difference
after the same mapping is
≤2.23e-15 for every uniform/SMR case, so the reported final differences
do not originate from inconsistent initial cell averages. The global
volume-weighted absolute Er L1 is:

| Grid and method | vs uniform N128 | vs Richardson estimate |
|---|---:|---:|
| Uniform N32 (same coarse width) | 8.28686e-6 | 8.82801e-6 |
| SMR current | 3.00957e-5 | 3.05585e-5 |
| SMR little-Π | 2.97647e-5 | 3.02267e-5 |
| SMR QIF Π point | 1.34398e-5 | 1.39135e-5 |
| SMR QIF Λ diagonal | 1.46109e-5 | 1.50833e-5 |
| Uniform N64 (same finest width) | 1.75059e-6 | 2.33412e-6 |

Thus the two QIF trials reduce current SMR error by factors 2.24
and 2.06 against N128 but **remain worse than uniform N32** on this
high-R mode. This is a real limitation of the tested flat-interface
schemes, not hidden by the report. The interface band within
`2/Nroot=0.0625` of either boundary occupies 25% of the volume but
contributes 87.4% of current SMR L1, 72.0% for QIF Π, and 74.2% for
QIF Λ. Outside that band, all SMR methods have mean absolute error
around `5.0e-6`, below the uniform N32 `8.29e-6`; the interface
contribution explains the global ranking. These numbers use a **numerical
reference** and one short nonlinear mode, so they do not establish a
general convergence order or that a particular stencil is invalid.
The N64-to-N128 uniform difference is `1.75e-6`, much smaller than
the SMR differences but still a finite reference uncertainty. The
Richardson column preserves the same qualitative ranking. Figure
`figure_athena_highR_uniform_reference.pdf` and CSV
`athena_highR_uniform_reference.csv` retain the full comparison.
Uniform input, rank-0 logs, HDF SHA hashes and Slurm records are in
`results/provenance/variable_limiter_uniform/`; full HDF/all-rank logs
are under `.../wor216_feng_runs_20261211/variable_limiter_highR_uniform/`.

### Smooth 10× variable opacity in Athena++

An **opt-in verification pgen extension only** permits a cell-averaged
oblique Er mode together with the existing smooth density slab. It is
guarded by `allow_oblique_variable_density=true`; the default remains
false. The new source commit is `3f174f33eb5e79ab9456d54a723815cd17ccd1a0`,
`src` tree `da159524a78cb5730c4d584b5b90fdd929800ea9`.
The rebuilt XD binary SHA-256 is
`702405f07bec166154bd3652c1531636f522af5441ccd034a5ecdf5fcf6fbfa1`.
The previous binary was preserved on XD. Generated XD build files
`src/defs.hpp` (NGHOST=2) and `Makefile` are archived under
`results/provenance/xd_build/`; the earlier report's NGHOST=3 label
was a documentation error. The actual prior XD binary had NGHOST=2,
and all static refinement runs completed with this even ghost count.

The new test uses the same 3D oblique radiation mode and fixed SMR slab,
`density_low=1`, `density_high=10`, `interface_width=0.05`,
constant microscopic opacity 4, and `fixed_flux_limiter=true`.
The actual output `sigma_R` spans approximately `1.6012e4` to
`1.5999e5`, nearly a factor 10. Gas is stationary and thermal coupling,
radiation force and mixed-frame terms are off. The density/opacity
profile is sampled at cell centers, not analytically cell averaged;
this is part of the tested discrete setup. All methods share the
same initial Er cell averages, timestep sequence `12×0.00025`,
and final time `0.003`.

Slurm 362633 was a one-step pilot and 362635 the 12-step four-method
SMR study (32 ranks); 362636 ran uniform N32/N64/N128 controls
(32/32/128 ranks). All 7 full runs converged every step. For the four
SMR runs, saved final Er minimum is `0.950095`, relative integrated
Er drift ≤`2.90e-16`, and maximum logged true linear relative
residual ≤`2.89e-11` against the `1e-10` target. Total FGMRES
iterations are current/little-Π/QIF Π/QIF Λ = `48/36/72/96`.
The uniform runs also converged; their maximum logged true linear
relative residual is below `1e-10` (see rank-0 logs). The pilot's
recorded sigma range verifies that the variable coefficient was used.
For these native FGMRES runs `fgmres_mg_vcycles=1`; the source applies
the MG preconditioner once per Krylov iteration
(`src/linear_solver/schur_native_fgmres.cpp`) and executes one V-cycle
per call (`src/linear_solver/linearMG/linearMG.cpp`). Consequently the
MG V-cycle counts equal the recorded FGMRES iteration totals for this
configuration (48/36/72/96). This equality is a call count, not an
assumption that FGMRES and MG work cost the same.

`analyze_highR_reference.py --final-time 0.003` applies exactly the
same conservative volume averaging as in the high-R study. Initial Er
matches across grids within `4.44e-16` after averaging. Global
volume-weighted absolute Er L1 against uniform N128 is:

| Grid and method | L1 vs uniform N128 | Interface-band fraction of global L1 |
|---|---:|---:|
| Uniform N32 (same coarse width) | 4.00363e-6 | 52.7% |
| SMR current | 6.97207e-6 | 62.9% |
| SMR little-Π | 6.90706e-6 | 62.5% |
| SMR QIF Π point | 6.71186e-6 | 61.5% |
| SMR QIF Λ diagonal | 6.63079e-6 | 61.0% |
| Uniform N64 (same finest width) | 8.40248e-7 | 54.1% |

The interface band occupies 25% of volume. In this smooth 10× case
the QIF stencils lower current SMR global L1 by only about 3.7–4.9%,
far less than the factor 2.2 of the high-R constant-opacity case.
All SMR variants remain worse than uniform N32 on this one mode.
The two-grid Richardson estimate gives the same ordering; its values
are in the CSV. This is a **numerical uniform reference**, not an
analytic solution. The smooth coefficient changes with resolution
because its center samples differ, and an abrupt opacity jump or
matter-coupled FLD is still untested. The comparison figure is
`figure_athena_varcoeff10_reference.pdf`; CSV and independent script
are versioned. All-rank raw runs are local under
`.../wor216_feng_runs_20261211/variable_coeff10_*`; rank-0 logs,
inputs, HDF SHA manifest and Slurm records are in
`results/provenance/variable_coeff10/`.

An attempted one-rank local pilot using an older local generated
`NGHOST=3` configuration failed before stepping because Athena++
requires an even ghost count for mesh refinement. It is excluded from
all results. The XD runs used `NGHOST=2` and are the accepted data.

### Smooth 100× variable opacity: the higher-order gain disappears

Using the same experimental binary, waveform, mesh, solver thresholds,
fixed timestep sequence and `interface_width=0.05`, we changed only
`density_high` from 10 to 100. Output `sigma_R` spans approximately
`1.6134e4`–`1.5998e6`. Slurm 362643 was the one-step pilot,
362644 the 12-step four-method SMR study, and 362645 the uniform
N32/N64/N128 controls. All completed without solver failure. The four
SMR runs have saved final Er minimum `0.9500405`, total Er relative
drift ≤`2.90e-16`, and maximum logged true linear relative residual
≤`1.15e-11`. FGMRES totals for current/little-Π/QIF Π/QIF Λ are
`36/36/60/72`; MG V-cycle totals are the same because the above
one-cycle-per-iteration configuration is retained. Uniform controls
also converged in all 12 steps,
with final Er >`0.95001`, energy drift ≤`2.90e-16`, and true linear
relative residual ≤`1.93e-12`.

The same conservative reference analysis gives the following global
L1 differences from uniform N128; initial Er cell averages agree to
`4.44e-16` after remapping:

| Grid and method | L1 vs uniform N128 | Mean L1 in refined half | Mean L1 outside refined half |
|---|---:|---:|---:|
| Uniform N32 | 4.06376e-6 | 2.72057e-7 | 7.85546e-6 |
| SMR current | 6.70038e-6 | 2.71426e-7 | 1.31293e-5 |
| SMR little-Π | 6.69029e-6 | 2.51239e-7 | 1.31293e-5 |
| SMR QIF Π | 6.66776e-6 | 2.27622e-7 | 1.31079e-5 |
| SMR QIF Λ | 6.65829e-6 | 2.18173e-7 | 1.30984e-5 |
| Uniform N64 | 8.99742e-7 | 5.35200e-8 | 1.74596e-6 |

The QIF trials reduce current global L1 by just 0.49–0.63%; all four
SMR methods remain above uniform N32. The refined half has much lower
mean error, and the unrefined half dominates global L1. The interface
band occupies 25% of volume and contributes about 21% of SMR L1;
unlike the high-R case, it is not the dominant spatial region. This
explains why improving only the interface interpolation has little
effect on the global metric at 100×. The coefficient is still smooth;
an abrupt material jump has not been qualified. The numerical N128
reference has finite error. Its N64-to-N128 L1 difference is
`8.99742e-7`; the separately reported two-grid Richardson estimate
preserves the same ordering. The observed current-to-QIF Λ global
change is only `4.21e-8`, far below the N64-to-N128 uniform difference;
this subpercent result is **not** strong evidence of a practical
accuracy gain. The contrast comparison is in
`figure_athena_varcoeff10_100_reference.pdf` and
`athena_varcoeff100_uniform_reference.csv`. Inputs, binary/source SHA,
rank-0 logs, HDF hashes, and Slurm records are in
`results/provenance/variable_coeff100/`.

## Reproduction and status

Run these with the system Python packages NumPy 2.3.5, SciPy 1.16.3,
SymPy 1.14.0, Matplotlib 3.10.7 (double precision):

```sh
python3 stencil_moments.py
python3 feng_1d_helmholtz.py --output results/table1_reproduction.csv
python3 feng_2d_slab_helmholtz.py --output results/helmholtz_2d_slab.csv
python3 feng_2d_slab_helmholtz.py --resolutions 16 32 64 --formulations point --contrast 10 --output results/helmholtz_2d_variable10.csv
python3 feng_2d_slab_helmholtz.py --resolutions 16 32 64 --formulations point --contrast 100 --output results/helmholtz_2d_variable100.csv
python3 feng_3d_face_oracle.py
python3 variable_coefficient_1d.py
python3 plot_2d_error_maps.py
python3 analyze_athena_literal_pi.py
python3 analyze_athena_lambda.py
python3 analyze_lambda_symmetry.py
python3 plot_preliminary.py
python3 analyze_variable_limiter_pilot.py --runs /home/kosuke/simulation/wor216_feng_runs_20261211/variable_limiter_n32 --out results/athena_variable_limiter_pilot.csv
python3 analyze_variable_limiter_pilot.py --runs /home/kosuke/simulation/wor216_feng_runs_20261211/variable_limiter_highR_n32 --out results/athena_variable_limiter_highR_pilot.csv
python3 analyze_highR_reference.py --uniform-root /home/kosuke/simulation/wor216_feng_runs_20261211/variable_limiter_highR_uniform --smr-root /home/kosuke/simulation/wor216_feng_runs_20261211/variable_limiter_highR_n32 --output results/athena_highR_uniform_reference.csv
python3 analyze_highR_reference.py --uniform-root /home/kosuke/simulation/wor216_feng_runs_20261211/variable_coeff10_uniform --smr-root /home/kosuke/simulation/wor216_feng_runs_20261211/variable_coeff10_main_n32 --final-time 0.003 --output results/athena_varcoeff10_uniform_reference.csv
python3 analyze_highR_reference.py --uniform-root /home/kosuke/simulation/wor216_feng_runs_20261211/variable_coeff100_uniform --smr-root /home/kosuke/simulation/wor216_feng_runs_20261211/variable_coeff100_main_n32 --final-time 0.003 --output results/athena_varcoeff100_uniform_reference.csv
```

`results/preliminary_report_ja.html` embeds the generated PNG figures and
explains the present scope in Japanese. The raw CSV files, source scripts,
and all figures are in this directory. No XD job or Athena++ binary was
used for the **new independent solver runs**; existing Athena++ provenance
is in the linked integrated prototype report.

**Unfinished:** full Feng 2D box-in-box, L-shaped corner, and 3D paper
problem reproductions; 3D/integrated variable-coefficient accuracy cases;
literal CI/QI comparison that resolves the printed CI ambiguity;
general corner/edge safety for Λ, Jacobian/matrix-free audits beyond
the tested planar interface, quantitative nonlinear FLD accuracy,
matter-radiation coupling, regrid,
corner, MPI, and MG performance trials. No practical production choice
between Feng's four stencils is justified yet.

The paper itself needs care for exact table reproduction. Section 5.1
describes a root box of width 0.5 and a first refined box of width
0.375 while also saying every level has the same cell count and implying
factor-two refinement; these statements do not jointly determine a
single 2:1 cell hierarchy. Section 7.1's 3D nested boxes have the
unambiguous factor-two widths 2, 1, 0.5. Table 7 also prints a 3-level
N=128 error `1.090e-4` with reported order 2.19, inconsistent with
neighboring rows (`4.960e-3` at N=64 and `2.728e-4` at N=256);
`1.090e-3` would match the printed order. We will preserve the printed
numbers separately from any independently reconstructed result.
